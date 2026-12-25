"""Long-text analysis: chunked model scoring, official-source findings, guidance."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

from src.official_sources import (
    OfficialSource,
    RiskMatch,
    find_risk_matches,
    sources_for_matches,
)
from src.predict import predict

CHUNK_CHARS = 600
MAX_ANALYSIS_CHARS = 100_000

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])")


class AnalysisError(ValueError):
    """Raised when a document cannot be analysed in a useful way."""


def _normalise_compatibility_ideographs(text: str) -> str:
    """Convert PDF-font radical variants to ordinary unified ideographs.

    Some PDFs map Chinese glyphs to Kangxi radicals or compatibility
    ideographs. Normalising just those ranges improves matching without
    changing full-width punctuation or ordinary text.
    """
    chars: list[str] = []
    for char in text:
        codepoint = ord(char)
        if (
            0x2E80 <= codepoint <= 0x2FDF
            or 0xF900 <= codepoint <= 0xFAFF
            or 0x2F800 <= codepoint <= 0x2FA1F
        ):
            chars.append(unicodedata.normalize("NFKC", char))
        else:
            chars.append(char)
    return "".join(chars)


@dataclass
class ChunkAnalysis:
    index: int
    text: str
    label: str
    score: float
    probability: float | None
    threshold: float
    probability_threshold: float | None
    model_name: str
    score_type: str
    notice: str = ""
    evidence: list[dict] = field(default_factory=list)


@dataclass
class DocumentAnalysis:
    text: str
    label: str
    probability: float | None
    probability_threshold: float | None
    model_name: str
    score_type: str
    notice: str
    chunks: list[ChunkAnalysis]
    peak_chunk: ChunkAnalysis
    skipped_chunks: int
    findings: list[RiskMatch]
    sources: list[OfficialSource]


@dataclass(frozen=True)
class GuidanceLink:
    label: str
    url: str


@dataclass(frozen=True)
class GuidanceItem:
    text: str
    links: tuple[GuidanceLink, ...] = ()


@dataclass(frozen=True)
class GuidanceStep:
    title: str
    items: tuple[GuidanceItem, ...]


def _segments(text: str) -> list[str]:
    """Split into sentence-like pieces without dropping any non-whitespace text."""
    pieces: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for part in _SENTENCE_SPLIT.split(line):
            part = part.strip()
            if not part:
                continue
            if len(part) <= CHUNK_CHARS:
                pieces.append(part)
                continue
            for start in range(0, len(part), CHUNK_CHARS):
                sub = part[start:start + CHUNK_CHARS].strip()
                if sub:
                    pieces.append(sub)
    return pieces


def split_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Pack sentence pieces into chunks no longer than max_chars."""
    chunks: list[str] = []
    buffer: list[str] = []
    size = 0
    for piece in _segments(text):
        piece_len = len(piece)
        if buffer and size + piece_len > max_chars:
            chunks.append("\n".join(buffer))
            buffer = []
            size = 0
        if piece_len > max_chars:
            # _segments already limits pieces; this branch is defensive.
            for start in range(0, piece_len, max_chars):
                chunk = piece[start:start + max_chars]
                if len(chunk) + size > max_chars and buffer:
                    chunks.append("\n".join(buffer))
                    buffer = []
                    size = 0
                if buffer:
                    buffer.append(chunk)
                    size += len(chunk) + 1
                else:
                    chunks.append(chunk)
            continue
        buffer.append(piece)
        size += piece_len + 1
    if buffer:
        chunks.append("\n".join(buffer))
    return chunks


def analyze_text(text: str, model=None, *, batch_predict=None) -> DocumentAnalysis:
    """Analyse arbitrary-length text using only the local model.

    Chunks are scored independently. A document is flagged when any chunk is
    flagged, and its probability is the highest chunk probability so a single
    risky passage is not diluted by a long benign attachment.
    """
    if not isinstance(text, str) or not text.strip():
        raise AnalysisError("请输入文字或上传包含文字的图片/文件。")
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()
    text = _normalise_compatibility_ideographs(text)
    if len(text) > MAX_ANALYSIS_CHARS:
        raise AnalysisError(
            f"文本超过 {MAX_ANALYSIS_CHARS:,} 个字符，请拆分后分别分析。"
        )
    chunks = split_text(text)
    if not chunks:
        raise AnalysisError("没有提取到可分析的文字。")

    batch_results = batch_predict(chunks) if batch_predict is not None else None
    if batch_results is not None and len(batch_results) != len(chunks):
        raise AnalysisError("模型返回的分段结果数量不一致。")
    scored: list[ChunkAnalysis] = []
    skipped = 0
    for index, chunk in enumerate(chunks):
        try:
            result = predict(chunk, model) if batch_results is None else batch_results[index]
        except ValueError:
            skipped += 1
            continue
        if result is None:
            skipped += 1
            continue
        scored.append(
            ChunkAnalysis(
                index=index,
                text=chunk,
                label=str(result["label"]),
                score=float(result["score"]),
                probability=result.get("probability"),
                threshold=float(result["threshold"]),
                probability_threshold=result.get("probability_threshold"),
                model_name=str(result["model_name"]),
                score_type=str(result["score_type"]),
                notice=str(result.get("notice") or ""),
                evidence=result.get("evidence") or [],
            )
        )
    if not scored:
        raise AnalysisError(
            "未能从文本中提取到模型可用的中文特征，请补充上下文或换一段内容。"
        )

    def peak_key(item: ChunkAnalysis) -> float:
        return item.probability if item.probability is not None else item.score

    peak = max(scored, key=peak_key)
    label = (
        "suspected_fraud"
        if any(item.label == "suspected_fraud" for item in scored)
        else "normal"
    )
    findings = find_risk_matches(text)
    return DocumentAnalysis(
        text=text,
        label=label,
        probability=peak.probability,
        probability_threshold=peak.probability_threshold,
        model_name=peak.model_name,
        score_type=peak.score_type,
        notice=peak.notice,
        chunks=scored,
        peak_chunk=peak,
        skipped_chunks=skipped,
        findings=findings,
        sources=sources_for_matches(findings),
    )


def merged_spans(matches: list[RiskMatch]) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent finding spans for HTML highlighting."""
    spans = sorted((match.start, match.end) for match in matches)
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def build_guidance(matches: list[RiskMatch]) -> list[GuidanceStep]:
    """Build short, actionable verification steps based on matched signals."""
    keys = {match.rule.key for match in matches}
    steps: list[GuidanceStep] = []

    stop_items = [
        GuidanceItem(
            "不要按对方要求转账，不提供验证码、银行卡号或密码，不开启屏幕共享，"
            "不点击或扫描来源不明的链接、二维码。若接到96110来电，请积极配合警方，"
            "立即停止转账并切断与对方的联系。"
        )
    ]
    steps.append(GuidanceStep("先停手", tuple(stop_items)))

    verify_items = [
        GuidanceItem(
            "先挂断或离开当前对话，使用自己独立找到的官方渠道核实。不要回拨短信中的号码，"
            "不要点击短信内的链接，也不要安装对方提供的 App。"
        )
    ]
    if keys & {"fake_customer_service", "million_cover", "points_clear"}:
        verify_items.append(
            GuidanceItem(
                "平台/银行客服：打开你平时使用的官方 App 或官网，从帮助/客服入口联系；"
                "或拨打银行卡背面或官网公布的客服电话。"
            )
        )
    if keys & {"safe_account", "police_impersonation"}:
        verify_items.append(
            GuidanceItem(
                "公检法：公检法机关没有所谓的“安全账户”。挂断后拨打110，"
                "或到就近派出所当面向警方核实。"
            )
        )
    if keys & {"acquaintance_loan", "boss_impersonation"}:
        verify_items.append(
            GuidanceItem(
                "熟人/领导：用原先保存的号码回拨，或通过共同认识的人确认身份；"
                "不要使用对方提供的新号码或陌生账号。"
            )
        )
    if keys & {"loan_upfront", "loan_flow", "credit_repair"}:
        verify_items.append(
            GuidanceItem(
                "贷款/征信：只通过持牌金融机构的官方 App、官网或线下网点办理。"
                "放款前收费、声称可以修复征信的，都不可信；可在手机官方应用商店核对 App，"
                "或拨打96110咨询。"
            )
        )
    if keys & {"unknown_link", "unknown_app", "delivery_lure", "virtual_currency"}:
        verify_items.append(
            GuidanceItem(
                "链接/二维码/App：不要点击或扫描，自己从手机官方应用商店或官网查找服务。"
                "国家反诈中心 App 提供可疑账号、App 与网址的风险查询，"
                "但必须从手机官方应用商店下载。"
            )
        )
    steps.append(GuidanceStep("换渠道核实", tuple(verify_items)))

    steps.append(
        GuidanceStep(
            "保留证据并举报",
            (
                GuidanceItem(
                    "保存短信、聊天记录、转账凭证和网址/App截图，不要删除；"
                    "可通过12321举报可疑短信、诈骗电话、不良App和网站；"
                    "也可在手机官方应用商店下载国家反诈中心 App，使用风险查询或一键反馈。"
                ),
            ),
        )
    )

    steps.append(
        GuidanceStep(
            "如果已经转账或泄露了验证码/密码",
            (
                GuidanceItem(
                    "立即拨打110并联系银行官方客服尝试止付；保留转账凭证和聊天记录，"
                    "尽快到附近派出所报案。若曾提供验证码、密码或开启屏幕共享，"
                    "马上联系银行/支付平台官方客服，修改密码并检查账户交易。"
                ),
            ),
        )
    )
    return steps
