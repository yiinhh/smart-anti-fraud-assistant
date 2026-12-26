"""Streamlit frontend for the Smart Anti-Fraud Assistant.

The page accepts pasted text and local image/document uploads. File parsing and
model inference stay on this machine. Official-language explanations come from
the static, versioned source set in src/official_sources.py.
"""
from __future__ import annotations

import hashlib
import html
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.analysis import (
    AnalysisError,
    DocumentAnalysis,
    GuidanceStep,
    analyze_text,
    build_guidance,
    merged_spans,
)
from src.file_extract import (
    MAX_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_LABEL,
    ExtractedDocument,
    FileExtractionError,
    extract_file,
)
from src.official_sources import (
    GENERAL_PRINCIPLE_QUOTE,
    GENERAL_PRINCIPLE_SOURCE,
    SOURCES,
    VERIFICATION_TOOLS,
    find_risk_matches,
)
from src.predict import load_model
from src.bert_predict import BertInferenceError, predict_bert_batch
from src.speech import (
    AUDIO_LIMIT_LABEL,
    MAX_AUDIO_BYTES,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_AUDIO_LABEL,
    SpeechError,
    SpeechTranscript,
    format_timestamp,
    transcribe_audio,
)

PAGE_TITLE = "智能反诈助手"
MAX_PASTED_CHARS = 20_000
MAX_FINDING_GROUPS = 8
MAX_FILE_MB = MAX_FILE_BYTES // (1024 * 1024)
MAX_AUDIO_MB = MAX_AUDIO_BYTES // (1024 * 1024)
UPLOAD_TYPES = [extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS]
AUDIO_UPLOAD_TYPES = [extension.lstrip(".") for extension in SUPPORTED_AUDIO_EXTENSIONS]
INPUT_MODES = {"text": "文字 / 文件", "voice": "语音对话"}
AUDIO_SAMPLE_PATH = Path(__file__).resolve().parent / "examples" / "fake_scam_call.wav"

MODEL_NAMES = {
    "logistic_regression": "逻辑回归",
    "bert": "BERT",
    "linear_svm": "线性 SVM",
    "multinomial_nb": "多项式朴素贝叶斯",
}
MODEL_MODES = {
    "logistic": "快速检测 · 逻辑回归",
    "bert": "语义检测 · BERT",
    "both": "双模型对比",
}
EXAMPLES = {
    "customer_service": (
        "您好，我是平台客服。系统显示您的账户存在异常，"
        "请先向安全账户转账验证，并把收到的验证码告诉我。"
    ),
    "course_notice": "明天上午九点在302教室上人工智能导论课，请带好笔记本。",
}
GENERAL_SOURCE_KEYS = ("jinzhou_police_app", "shenzhen_police_warning", "report_12321")

PAGE_CSS = """
<style>
  :root {
    --af-ink: #19352e;
    --af-soft: #334a41;
    --af-muted: #6c7f76;
    --af-accent: #246957;
    --af-danger: #a03f30;
    --af-warn: #a36a21;
    --af-ok: #1e6951;
    --af-line: rgba(25, 53, 46, .13);
    --af-panel: rgba(255, 255, 255, .38);
  }
  header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {
    display: none !important;
  }
  .stApp {
    background: linear-gradient(145deg, #f5fbf7 0%, #eef6f4 47%, #fbf7ef 100%);
    background-attachment: fixed;
    color: var(--af-ink);
  }
  [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: transparent;
  }
  .block-container {
    max-width: 900px;
    padding-top: 3.4rem;
    padding-bottom: 3.2rem;
  }
  .af-hero {
    margin-bottom: 2.2rem;
    max-width: 760px;
  }
  .af-kicker {
    color: #56766c;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .16em;
    margin-bottom: .8rem;
    text-transform: uppercase;
  }
  .af-title {
    color: var(--af-ink);
    font-family: Georgia, "Songti SC", "STSong", "SimSun", serif;
    font-size: clamp(2.35rem, 6vw, 3.65rem);
    font-weight: 600;
    letter-spacing: -.035em;
    line-height: 1.08;
    margin: 0;
  }
  .af-subtitle {
    color: var(--af-soft);
    font-size: 1rem;
    line-height: 1.8;
    margin: .95rem 0 0;
    max-width: 690px;
  }
  .af-label {
    color: var(--af-soft);
    display: block;
    font-size: .84rem;
    font-weight: 650;
    letter-spacing: .01em;
    margin: 0 0 .5rem;
  }
  div[data-testid="stTextArea"] textarea {
    background: rgba(255, 255, 255, .62);
    border: 1px solid var(--af-line);
    border-radius: 16px;
    box-shadow: none;
    color: var(--af-ink);
    font-size: .97rem;
    line-height: 1.75;
    padding: 1rem 1.05rem;
  }
  div[data-testid="stTextArea"] textarea:focus {
    border-color: #488c78;
    box-shadow: 0 0 0 3px rgba(36, 105, 87, .09);
  }
  div[data-testid="stTextArea"] textarea::placeholder { color: #97a7a0; }
  .af-or {
    align-items: center;
    color: #7a8f86;
    display: flex;
    font-size: .78rem;
    gap: .8rem;
    letter-spacing: .04em;
    margin: 1.15rem 0 .7rem;
  }
  .af-or::before, .af-or::after {
    background: var(--af-line);
    content: "";
    flex: 1;
    height: 1px;
  }
  div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, .40);
    border: 1px dashed rgba(25, 53, 46, .22);
    border-radius: 16px;
    padding: .75rem .9rem;
  }
  div[data-testid="stFileUploader"] section > div { padding: .15rem 0; }
  div[data-testid="stFileUploader"] button {
    background: transparent;
    border: 1px solid rgba(36, 105, 87, .35);
    border-radius: 999px;
    color: var(--af-accent);
    font-weight: 600;
  }
  div[data-testid="stFileUploaderFile"] { color: var(--af-soft); }
  div[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
  section[data-testid="stFileUploaderDropzone"] {
    align-items: center;
    display: flex;
    gap: .75rem;
  }
  section[data-testid="stFileUploaderDropzone"]::after {
    color: var(--af-muted);
    content: "也可以把文件拖到这里";
    font-size: .82rem;
    white-space: nowrap;
  }
  section[data-testid="stFileUploaderDropzone"] button p { font-size: 0; }
  section[data-testid="stFileUploaderDropzone"] button p::after {
    content: "选择文件";
    font-size: .86rem;
  }
  .af-helper {
    color: var(--af-muted);
    font-size: .82rem;
    line-height: 1.65;
    margin: .65rem 0 0;
  }
  div[data-testid="stButton"] > button[kind="primary"] {
    background: #1b4e40;
    border: 0;
    border-radius: 999px;
    box-shadow: 0 8px 22px rgba(27, 78, 64, .16);
    color: #fff;
    font-weight: 650;
    padding: .62rem 1.35rem;
  }
  div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #143d32;
    color: #fff;
  }
  div[data-testid="stPopover"] > div > button {
    background: transparent;
    border: 0;
    color: var(--af-muted);
    font-size: .82rem;
    padding: .3rem 0;
  }
  div[data-testid="stPopover"] > div > button:hover {
    color: var(--af-accent);
  }
  .af-report {
    margin-top: 2.6rem;
    padding-top: 1.35rem;
    border-top: 1px solid var(--af-line);
  }
  .af-report-eyebrow {
    color: #70877d;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .14em;
    margin-bottom: 1.15rem;
    text-transform: uppercase;
  }
  .af-report-top {
    align-items: flex-end;
    display: flex;
    gap: 2rem;
    justify-content: space-between;
  }
  .af-judgment-label, .af-prob-label {
    color: var(--af-muted);
    display: block;
    font-size: .78rem;
    letter-spacing: .04em;
    margin-bottom: .2rem;
  }
  .af-verdict {
    font-family: Georgia, "Songti SC", "STSong", "SimSun", serif;
    font-size: clamp(2.15rem, 5.3vw, 3.05rem);
    font-weight: 600;
    letter-spacing: -.03em;
    line-height: 1.15;
    margin: 0;
  }
  .af-verdict.fraud { color: var(--af-danger); }
  .af-verdict.caution { color: var(--af-warn); }
  .af-verdict.normal { color: var(--af-ok); }
  .af-prob {
    flex: 0 0 auto;
    text-align: right;
  }
  .af-prob-number {
    color: var(--af-ink);
    display: block;
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(3rem, 8vw, 4.9rem);
    font-variant-numeric: tabular-nums;
    font-weight: 500;
    letter-spacing: -.05em;
    line-height: .95;
  }
  .af-prob-caption {
    color: var(--af-muted);
    display: block;
    font-size: .78rem;
    line-height: 1.55;
    margin-top: .5rem;
    max-width: 260px;
  }
  .af-summary {
    color: var(--af-soft);
    font-size: .98rem;
    line-height: 1.8;
    margin: 1.35rem 0 0;
    max-width: 760px;
  }
  .af-meta {
    color: var(--af-muted);
    font-size: .78rem;
    line-height: 1.75;
    margin: .8rem 0 0;
  }
  .af-caution {
    color: #82522d;
    font-size: .85rem;
    line-height: 1.7;
    margin: .75rem 0 0;
  }
  .af-section {
    margin-top: 2.15rem;
  }
  .af-section-title {
    color: var(--af-ink);
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: .01em;
    margin: 0 0 .3rem;
  }
  .af-section-lead {
    color: var(--af-muted);
    font-size: .82rem;
    line-height: 1.65;
    margin: 0 0 .75rem;
  }
  .af-finding {
    border-bottom: 1px solid var(--af-line);
    padding: .95rem 0 1.05rem;
  }
  .af-finding:last-child { border-bottom: 0; padding-bottom: 0; }
  .af-finding-head {
    align-items: baseline;
    display: flex;
    flex-wrap: wrap;
    gap: .55rem;
    line-height: 1.5;
  }
  .af-risk-tag {
    color: var(--af-danger);
    display: inline-block;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .04em;
    min-width: 5.2em;
  }
  .af-risk-tag.medium { color: #8a6a2f; }
  .af-finding-title {
    color: var(--af-ink);
    font-size: .96rem;
    font-weight: 650;
  }
  .af-snippet {
    color: #3e5148;
    font-size: .89rem;
    line-height: 1.7;
    margin: .42rem 0 0;
  }
  .af-snippet span {
    background: rgba(176, 84, 57, .10);
    border-radius: 3px;
    padding: .06rem .18rem;
  }
  .af-official {
    border-left: 2px solid rgba(25, 53, 46, .18);
    color: #45584f;
    font-size: .86rem;
    line-height: 1.75;
    margin: .55rem 0 0;
    padding-left: .85rem;
  }
  .af-source {
    color: var(--af-muted);
    font-size: .77rem;
    line-height: 1.65;
    margin: .4rem 0 0;
  }
  .af-empty-note {
    color: var(--af-soft);
    font-size: .93rem;
    line-height: 1.75;
    margin: .1rem 0 .65rem;
  }
  .af-principle {
    color: #47594f;
    font-size: .87rem;
    line-height: 1.75;
    margin: .55rem 0 0;
  }
  .af-steps {
    color: var(--af-soft);
    margin: .55rem 0 0;
    padding-left: 1.25rem;
  }
  .af-steps > li {
    font-size: .93rem;
    line-height: 1.8;
    margin: 0 0 1rem;
    padding-left: .25rem;
  }
  .af-step-title {
    color: var(--af-ink);
    font-weight: 650;
  }
  .af-step-body p { margin: .18rem 0 0; }
  .af-channels {
    color: var(--af-muted);
    font-size: .80rem;
    line-height: 1.8;
    margin-top: 1.2rem;
  }
  .af-fulltext {
    background: var(--af-panel);
    border: 1px solid rgba(25, 53, 46, .10);
    border-radius: 16px;
    color: #30463d;
    font-size: .92rem;
    line-height: 1.85;
    max-height: 350px;
    overflow-y: auto;
    overflow-wrap: anywhere;
    padding: 1rem 1.1rem;
    white-space: pre-wrap;
  }
  .af-fulltext mark {
    background: rgba(176, 84, 57, .17);
    border-radius: 3px;
    color: inherit;
    padding: .03rem .12rem;
  }
  .af-speech-transcript {
    background: var(--af-panel);
    border: 1px solid rgba(25, 53, 46, .10);
    border-radius: 16px;
    max-height: 420px;
    overflow-y: auto;
    padding: .35rem 1rem;
  }
  .af-speech-turn {
    display: flex;
    gap: .85rem;
    padding: .62rem 0;
    border-bottom: 1px solid var(--af-line);
  }
  .af-speech-turn:last-child { border-bottom: 0; }
  .af-speech-time {
    color: var(--af-muted);
    flex: 0 0 auto;
    font-size: .74rem;
    font-variant-numeric: tabular-nums;
    line-height: 1.85;
    min-width: 7.2em;
    white-space: nowrap;
  }
  .af-speech-text {
    color: #30463d;
    font-size: .92rem;
    line-height: 1.78;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
  }
  .af-speech-text mark {
    background: rgba(176, 84, 57, .17);
    border-radius: 3px;
    color: inherit;
    padding: .03rem .12rem;
  }
  .af-source-list {
    color: var(--af-muted);
    font-size: .78rem;
    line-height: 1.75;
    margin: .7rem 0 0;
    padding-left: 1.1rem;
  }
  .af-source-list li { margin-bottom: .55rem; }
  .af-footer {
    color: #869991;
    font-size: .74rem;
    line-height: 1.7;
    margin-top: 2.4rem;
    padding-top: 1rem;
    border-top: 1px solid var(--af-line);
  }
  a { color: var(--af-accent); text-underline-offset: .16em; }
  @media (max-width: 640px) {
    .block-container { padding: 2.4rem 1rem 2.5rem; }
    .af-report-top { align-items: flex-start; flex-direction: column; gap: 1.2rem; }
    .af-prob { text-align: left; }
    .af-prob-caption { max-width: none; }
    .af-speech-turn { flex-direction: column; gap: .15rem; }
    .af-speech-time { line-height: 1.4; }
  }
</style>
"""


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _esc_breaks(value: Any) -> str:
    return _esc(value).replace("\n", "<br>")


def _percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number * 100:.1f}%"


def _model_label(name: Any) -> str:
    value = str(name) if name is not None else ""
    return MODEL_NAMES.get(value, value or "未知模型")


def _source_link(source_key: str) -> str:
    source = SOURCES[source_key]
    href = html.escape(source.url, quote=True)
    return (
        f'<a href="{href}" target="_blank" rel="noopener noreferrer">'
        f'{_esc(source.title)}</a>'
    )


def _highlighted_html_with_matches(text: str, matches) -> str:
    parts: list[str] = []
    cursor = 0
    for start, end in merged_spans(matches):
        parts.append(_esc_breaks(text[cursor:start]))
        parts.append(f"<mark>{_esc_breaks(text[start:end])}</mark>")
        cursor = end
    parts.append(_esc_breaks(text[cursor:]))
    return "".join(parts)


def _highlighted_html(text: str, report: DocumentAnalysis) -> str:
    return _highlighted_html_with_matches(text, report.findings)


def _speech_transcript_html(speech: SpeechTranscript) -> str:
    parts: list[str] = ['<div class="af-speech-transcript" aria-label="语音转写片段">']
    for segment in speech.segments:
        matches = find_risk_matches(segment.text)
        body = _highlighted_html_with_matches(segment.text, matches)
        parts.extend(
            [
                '<div class="af-speech-turn">',
                f'<span class="af-speech-time">{format_timestamp(segment.start)}–{format_timestamp(segment.end)}</span>',
                f'<div class="af-speech-text">{body}</div>',
                "</div>",
            ]
        )
    parts.append("</div>")
    return "".join(parts)


def _finding_groups(report: DocumentAnalysis) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for match in report.findings:
        group = grouped.setdefault(
            match.rule.key, {"rule": match.rule, "matches": []}
        )
        group["matches"].append(match)
    groups = list(grouped.values())
    for group in groups:
        group["matches"].sort(key=lambda item: item.start)
    groups.sort(
        key=lambda group: (
            -group["rule"].severity,
            group["matches"][0].start,
        )
    )
    return groups


def _finding_snippet(match) -> str:
    text = " ".join(match.text.split())
    if len(text) > 88:
        text = text[:85] + "…"
    return text


def _render_report(
    report: DocumentAnalysis,
    extraction: ExtractedDocument | None,
    input_mode: str,
    file_name: str | None,
    comparison: dict[str, DocumentAnalysis] | None = None,
    speech: SpeechTranscript | None = None,
) -> None:
    parts: list[str] = ['<section class="af-report" aria-live="polite">']
    is_fraud = report.label == "suspected_fraud"
    is_speech = speech is not None
    high_findings = any(match.rule.severity >= 3 for match in report.findings)
    if is_speech:
        if is_fraud:
            verdict_class, verdict_title = "fraud", "疑似正在被诈骗"
        elif high_findings:
            verdict_class, verdict_title = "caution", "出现高风险话术，需核实"
        elif report.findings:
            verdict_class, verdict_title = "caution", "发现可疑话术，需核实"
        else:
            verdict_class, verdict_title = "normal", "未发现明显诈骗引导"
    else:
        verdict_class = "fraud" if is_fraud else "normal"
        verdict_title = "疑似诈骗" if is_fraud else "未发现明显风险"
    judgment_label = "语音对话研判" if is_speech else "模型判断"

    if is_fraud:
        summary = (
            "语音转写显示，对话中存在较高的诈骗风险。对话中的另一方可能正在被诱导"
            "转账、提供验证码或开启屏幕共享；请立即提醒其停止操作，并通过官方渠道核实。"
            if is_speech
            else "模型提示该内容存在较高的诈骗风险。请先停止转账、提供验证码或密码、"
            "开启屏幕共享等操作，再通过下方官方渠道核实。"
        )
    elif high_findings:
        summary = (
            "模型概率未达到判定阈值，但对话中出现了官方资料列出的高风险话术。"
            "请先暂停对话中的操作并核实，尤其注意被劝的一方可能正在受骗。"
            if is_speech
            else "模型分数未达到判定阈值，但文本出现了官方资料列出的高风险话术，"
            "建议优先按下方步骤核实。"
        )
    elif report.findings:
        summary = (
            "模型概率未达到判定阈值，但对话中出现了需要核实的风险话术。"
            "不要仅凭模型结果放心，请通过官方渠道确认。"
            if is_speech
            else "模型分数未达到判定阈值，但文本含有需要核实的风险话术。"
            "不要仅凭模型结果放心，请通过官方渠道确认。"
        )
    else:
        summary = (
            "目前未发现在转写文本中有明显的诈骗信号。这不等于安全；语音转写可能出错，"
            "只要对话中涉及转账、验证码、陌生链接或屏幕共享，仍需核实。"
            if is_speech
            else "模型没有发现明显的诈骗风险信号。这不等于安全；"
            "涉及转账、验证码、陌生链接或屏幕共享时，仍请通过官方渠道核实。"
        )

    probability_text = _percent(report.probability) if report.probability is not None else f"{report.peak_chunk.score:.3f}"
    probability_caption = (
        "模型估计的诈骗概率"
        + ("（按最可疑片段计）" if len(report.chunks) > 1 else "")
        if report.probability is not None
        else "原始风险分数（未经概率校准）"
    )
    threshold_text = (
        f"判定阈值 {_percent(report.probability_threshold)}"
        if report.probability_threshold is not None
        else f"原始判定阈值 {report.peak_chunk.threshold:.3f}"
    )
    model_bits = [
        f"本地模型：{_model_label(report.model_name)}",
        f"分段：{len(report.chunks)}",
        threshold_text,
    ]
    if report.probability is not None:
        model_bits.append("概率已在验证集校准")
    if report.skipped_chunks:
        model_bits.append(f"跳过无可用特征片段：{report.skipped_chunks}")
    meta = " · ".join(model_bits)
    if comparison:
        probability_text = "—"
        probability_caption = "双模型分数分别展示，不合并为概率"
        meta = "双模型独立判断 · 任一模型提示风险即建议核实"
        if is_speech:
            summary = (
                "至少一个模型提示对话中存在诈骗风险。请立即提醒对话中的一方停止操作，"
                "并结合两种结果与官方渠道核实。"
                if is_fraud
                else "两个模型均未在转写文本中发现明显风险，但这不代表安全。"
                "涉及转账、验证码或陌生链接时，仍请通过官方渠道核实。"
            )
        else:
            summary = ("至少一个模型提示存在诈骗风险。请暂缓涉及资金或账户的操作，结合两种结果与官方渠道核实。"
                       if is_fraud else "两个模型均未发现明显风险，但这不代表安全。涉及资金、验证码或陌生链接时，仍请通过官方渠道核实。")

    if input_mode == "voice":
        source_desc = f"语音对话：{_esc(file_name or '未命名音频')}"
        if speech is not None:
            source_desc += (
                f" · 时长 {format_timestamp(speech.duration_seconds)}"
                f" · 转写模型：{_esc(speech.model_name)}"
                f" · 片段：{len(speech.segments)}"
            )
        source_desc += f" · 转写字符数：{len(report.text)}"
    else:
        if input_mode == "file":
            source_desc = f"文件：{_esc(file_name or '未命名文件')}"
        elif input_mode == "file+text":
            source_desc = f"文件 + 补充文字：{_esc(file_name or '未命名文件')}"
        else:
            source_desc = "粘贴文字"
        if extraction is not None:
            source_desc += f" · 解析方式：{_esc(extraction.method)}"
            if extraction.pages is not None:
                source_desc += f" · 页数：{extraction.pages}"
            if extraction.images_ocr:
                source_desc += f" · OCR 图片数：{extraction.images_ocr}"
            if extraction.ocr_confidence is not None:
                source_desc += f" · OCR 平均置信度：{extraction.ocr_confidence * 100:.1f}%"
        source_desc += f" · 字符数：{len(report.text)}"

    report_eyebrow = "语音对话分析报告" if is_speech else "分析报告"
    parts.extend(
        [
            f'<div class="af-report-eyebrow">{report_eyebrow}</div>',
            '<div class="af-report-top">',
            '<div>',
            f'<span class="af-judgment-label">{judgment_label}</span>',
            f'<h2 class="af-verdict {verdict_class}">{verdict_title}</h2>',
            '</div>',
            '<div class="af-prob">',
            f'<span class="af-prob-number">{probability_text}</span>',
            f'<span class="af-prob-caption">{probability_caption}</span>',
            '</div>',
            '</div>',
            f'<p class="af-summary">{_esc(summary)}</p>',
            f'<p class="af-meta">{_esc(meta)}</p>',
            f'<p class="af-meta">{source_desc}</p>',
        ]
    )
    if report.probability is None and not comparison:
        parts.append(
            '<p class="af-caution">当前模型未提供校准概率，所示数值仅为模型原始评分，'
            "不能解释为真实诈骗发生概率。</p>"
        )
    if comparison:
        parts.append('<div class="af-section"><h3 class="af-section-title">两种模型的独立判断</h3>')
        for key, item in comparison.items():
            risk = item.label == "suspected_fraud"
            score = item.peak_chunk.score
            threshold = item.peak_chunk.threshold
            score_info = (f"校准概率 {_percent(item.probability)} · 校准阈值 {_percent(item.probability_threshold)}"
                          if item.probability is not None and item.probability_threshold is not None
                          else f"原始评分 {score:.3f} · 判定阈值 {threshold:.3f}（未校准）")
            parts.append(f'<div class="af-finding"><div class="af-finding-head"><span class="af-finding-title">{_esc(_model_label(item.model_name))}</span></div>'
                         f'<h3 class="af-verdict {"fraud" if risk else "normal"}">{"疑似诈骗" if risk else "未发现明显风险"}</h3>'
                         f'<p class="af-meta">{_esc(score_info)} · 已检测 {len(item.chunks)} 个片段 · 跳过 {item.skipped_chunks} 个片段</p></div>')
        if len({r.label for r in comparison.values()}) > 1:
            parts.append('<p class="af-caution">两种模型判断不一致，不能据此认定消息安全。请结合完整上下文并通过官方渠道核实。</p>')
        else:
            parts.append('<p class="af-section-lead">本次判断一致，不代表结果一定正确。</p>')
        parts.append('<p class="af-section-lead">两种模型的阈值分别由验证集确定；原始分数不可横向比较或直接求平均。</p></div>')
    if "当前文本较短" in report.notice:
        parts.append(
            '<p class="af-caution">当前文本较短，模型对此类样本的识别能力有限，'
            "请结合完整上下文和官方渠道核实。</p>"
        )
    if extraction is not None and extraction.warnings:
        parts.append(
            '<p class="af-caution">'
            + " ".join(_esc(warning) for warning in extraction.warnings)
            + "</p>"
        )
    if is_speech and speech is not None and speech.warnings:
        parts.append(
            '<p class="af-caution">'
            + " ".join(_esc(warning) for warning in speech.warnings)
            + "</p>"
        )

    parts.append('<div class="af-section">')
    parts.append('<h3 class="af-section-title">值得注意的内容</h3>')
    groups = _finding_groups(report)
    if groups:
        parts.append(
            '<p class="af-section-lead">以下片段与公开官方资料中的常见诈骗话术相符；'
            "这只是核实线索，不是事实或法律认定。</p>"
        )
        for group in groups[:MAX_FINDING_GROUPS]:
            rule = group["rule"]
            matches = group["matches"]
            snippets = "；".join(
                f"“{_esc(_finding_snippet(match))}”" for match in matches[:2]
            )
            if len(matches) > 2:
                snippets += f" 等 {len(matches)} 处"
            severity_class = "" if rule.severity >= 3 else " medium"
            severity_label = "高风险提示" if rule.severity >= 3 else "需核实"
            source = SOURCES[rule.source_key]
            parts.extend(
                [
                    '<div class="af-finding">',
                    '<div class="af-finding-head">',
                    f'<span class="af-risk-tag{severity_class}">{severity_label}</span>',
                    f'<span class="af-finding-title">{_esc(rule.title)}</span>',
                    "</div>",
                    f'<p class="af-snippet">文本片段：<span>{snippets}</span></p>',
                    f'<p class="af-official"><strong>官方资料摘录：</strong>'
                    f'{_esc(rule.official_quote)}</p>',
                    f'<p class="af-source">来源：{_source_link(rule.source_key)}'
                    f' · {_esc(source.organization)} · {_esc(source.published)}</p>',
                    "</div>",
                ]
            )
        if len(groups) > MAX_FINDING_GROUPS:
            parts.append(
                f'<p class="af-section-lead">另有 {len(groups) - MAX_FINDING_GROUPS} 组'
                "官方风险提示未在上方展开；相关文字已在原文中高亮。</p>"
            )
    else:
        parts.append(
            '<p class="af-empty-note">未匹配到内置官方资料中的具体诈骗话术。'
            "模型结果仍应结合上下文判断，不要仅凭本页结论转账或提供验证码。</p>"
        )
        parts.append(
            f'<p class="af-principle">官方通用提醒：'
            f'“{_esc(GENERAL_PRINCIPLE_QUOTE)}” '
            f'{_source_link(GENERAL_PRINCIPLE_SOURCE.key)}</p>'
        )
    parts.append("</div>")

    guidance: list[GuidanceStep] = build_guidance(report.findings)
    parts.extend(
        [
            '<div class="af-section">',
            '<h3 class="af-section-title">下一步怎么核实</h3>',
            '<p class="af-section-lead">先停止操作，再到官方渠道确认；'
            "不要使用可疑短信里提供的电话、链接或 App。</p>",
            '<ol class="af-steps">',
        ]
    )
    for step in guidance:
        parts.append("<li>")
        parts.append(f'<span class="af-step-title">{_esc(step.title)}</span>')
        parts.append('<div class="af-step-body">')
        for item in step.items:
            parts.append(f"<p>{_esc(item.text)}</p>")
        parts.append("</div></li>")
    parts.append("</ol>")
    parts.append(
        '<div class="af-channels">'
        "举报与咨询："
        '<a href="https://www.12321.cn/" target="_blank" rel="noopener noreferrer">'
        "12321 网络不良与垃圾信息举报受理中心</a>；"
        "96110（全国反诈预警劝阻专线）；110（紧急报警，已转账请拨打）。<br>"
        "国家反诈中心 App 请从手机官方应用商店下载；涉及公司或网站时，可在"
        f'<a href="{html.escape(VERIFICATION_TOOLS[0]["url"], quote=True)}" '
        'target="_blank" rel="noopener noreferrer">国家企业信用信息公示系统</a>'
        "与"
        f'<a href="{html.escape(VERIFICATION_TOOLS[1]["url"], quote=True)}" '
        'target="_blank" rel="noopener noreferrer">工信部ICP备案查询</a>'
        "核对；登记或备案不等于安全。"
        "</div>"
    )
    parts.append("</div>")

    if is_speech and speech is not None:
        transcript_title = "语音转写与标注"
        transcript_lead = (
            "按语音停顿切分为片段，时间戳对应原始录音。底色标出的文字对应上方列出的"
            "官方风险话术；说话人身份未自动确认。"
        )
        transcript_body = _speech_transcript_html(speech)
    else:
        transcript_title = "提取文本与标注"
        transcript_lead = "底色标出的文字对应上方列出的官方风险话术。完整摘录如下。"
        transcript_body = (
            f'<div class="af-fulltext">{_highlighted_html(report.text, report)}</div>'
        )
    parts.extend(
        [
            '<div class="af-section">',
            f'<h3 class="af-section-title">{transcript_title}</h3>',
            f'<p class="af-section-lead">{transcript_lead}</p>',
            transcript_body,
            "</div>",
        ]
    )

    used_keys: list[str] = []
    for source in report.sources:
        if source.key not in used_keys:
            used_keys.append(source.key)
    for key in GENERAL_SOURCE_KEYS:
        if key not in used_keys:
            used_keys.append(key)
    parts.extend(
        [
            '<div class="af-section">',
            '<h3 class="af-section-title">官方资料</h3>',
            '<p class="af-section-lead">页面内为公开官方资料的固定摘录，'
            "资料核验日期为 2026-12-21；系统不实时抓取网页，原始链接仍是最终依据。</p>",
            '<ul class="af-source-list">',
        ]
    )
    for key in used_keys:
        source = SOURCES[key]
        parts.append(
            "<li>"
            f"{_source_link(key)} · {_esc(source.organization)} · {_esc(source.published)}"
            "</li>"
        )
    parts.append("</ul>")
    parts.append("</div>")

    parts.append(
        '<p class="af-footer">模型分数与概率均为模型估计，不是事实认定；'
        "语音转写、OCR 与关键词匹配都可能出错。仅用于课程演示与风险提醒，"
        "不构成法律或事实认定。</p>"
    )
    parts.append("</section>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _fill_example(example: str) -> None:
    st.session_state["message"] = example
    st.session_state["analysis"] = None


def _use_sample_audio() -> None:
    st.session_state["voice_use_sample"] = True
    st.session_state["analysis"] = None


@st.cache_resource(show_spinner="正在加载识别模型…")
def _get_model():
    return load_model()


def _bert_ready() -> bool:
    """Whether the optional BERT weights and a Python environment are present."""
    try:
        from src.bert_predict import BERT_MODEL
        weight = BERT_MODEL / "model.safetensors"
        if not weight.is_file() or weight.stat().st_size < 1_000_000:
            return False
        if (
            (Path(__file__).resolve().parent / ".venv" / "bert" / "Scripts" / "python.exe").is_file()
            or (Path(__file__).resolve().parent / ".venv" / "bert" / "bin" / "python").is_file()
        ):
            return True
        import importlib.util
        return bool(
            importlib.util.find_spec("torch")
            and importlib.util.find_spec("transformers")
        )
    except Exception:
        return False


def _audio_mime(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".webm": "audio/webm",
        ".aac": "audio/aac",
        ".opus": "audio/ogg",
    }.get(suffix, "audio/wav")


def _audio_token(filename: str | None, data: bytes) -> str:
    if not data:
        return ""
    return f"{filename or ''}:{hashlib.sha256(data).hexdigest()}"


def _analyze_models(analysis_text: str, mode: str):
    """Run the selected local model(s) and return (comparison, display report)."""
    comparison: dict[str, DocumentAnalysis] = {}
    if mode in ("logistic", "both"):
        comparison["logistic"] = analyze_text(analysis_text, _get_model())
    if mode in ("bert", "both"):
        comparison["bert"] = analyze_text(analysis_text, batch_predict=predict_bert_batch)
    if not comparison:
        raise AnalysisError("请选择一种识别模式。")
    # Conservative presentation: show the flagged model's report when models disagree.
    report = next(
        (item for item in comparison.values() if item.label == "suspected_fraud"),
        next(iter(comparison.values())),
    )
    return comparison, report


def _current_signature(
    message: str,
    uploaded_file,
    mode: str = "logistic",
    *,
    input_mode: str = "text",
    audio_token: str = "",
) -> str:
    if input_mode == "voice":
        return hashlib.sha256(
            f"voice\x00{mode}\x00{audio_token}".encode("utf-8")
        ).hexdigest()
    if uploaded_file is None:
        file_token = ""
    else:
        file_token = getattr(uploaded_file, "file_id", None) or (
            f"{uploaded_file.name}:{uploaded_file.size}"
        )
    return hashlib.sha256(
        f"text\x00{mode}\x00{file_token}\x00{message}".encode("utf-8")
    ).hexdigest()


st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.markdown(PAGE_CSS, unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="af-hero">
      <div class="af-kicker">反诈信息分析 · 课程项目</div>
      <h1 class="af-title">{PAGE_TITLE}</h1>
      <p class="af-subtitle">粘贴短信，上传截图、PDF、Word 等文件，或录制一段两个人的对话语音。选择本地识别模型，查看诈骗风险判断、官方资料列出的可疑话术，以及下一步核实路径。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("message", "")
st.session_state.setdefault("analysis", None)
st.session_state.setdefault("input_mode", "text")
st.session_state.setdefault("voice_source", "麦克风录音")
st.session_state.setdefault("voice_use_sample", False)
bert_ready = _bert_ready()
st.session_state.setdefault("model_mode", "both" if bert_ready else "logistic")

st.markdown('<span class="af-label">选择输入方式</span>', unsafe_allow_html=True)
input_cols = st.columns(2)
for col, (key, label) in zip(input_cols, INPUT_MODES.items()):
    with col:
        if st.button(
            label,
            key=f"input_{key}",
            type="primary" if st.session_state["input_mode"] == key else "secondary",
            use_container_width=True,
        ):
            st.session_state["input_mode"] = key
            if key == "text":
                st.session_state["voice_use_sample"] = False
            st.session_state["analysis"] = None
            st.rerun()
input_mode_ui = st.session_state["input_mode"]

st.markdown('<span class="af-label">选择识别模式</span>', unsafe_allow_html=True)
mode_cols = st.columns(3)
for col, (key, label) in zip(mode_cols, MODEL_MODES.items()):
    with col:
        if st.button(label, key=f"mode_{key}", type="primary" if st.session_state["model_mode"] == key else "secondary", use_container_width=True):
            st.session_state["model_mode"] = key
            st.session_state["analysis"] = None
            st.rerun()
mode = st.session_state["model_mode"]
st.caption("逻辑回归：识别文字特征与常见话术，速度快、便于解释；BERT：利用上下文语义与词序判断，需要更多计算。两者各有局限，双模型模式可辅助发现分歧。")
st.caption(f"当前模式：{MODEL_MODES[mode]}" + ("（BERT 需加载权重，分析可能等待数十秒）" if mode != "logistic" else ""))
if not bert_ready:
    st.caption("当前机器未检测到可用的 BERT 权重和运行环境，已默认使用快速检测；需要 BERT 时请按 README 配置后重启。")

message = ""
uploaded_file = None
voice_audio = None
voice_source = st.session_state.get("voice_source", "麦克风录音")
audio_name = None
audio_bytes = b""

if input_mode_ui == "text":
    st.markdown('<span class="af-label">短信、聊天记录或可疑文字</span>', unsafe_allow_html=True)
    message = st.text_area(
        "短信或聊天记录",
        key="message",
        height=170,
        max_chars=MAX_PASTED_CHARS,
        label_visibility="collapsed",
        placeholder="把短信、聊天记录或一段可疑文字粘贴到这里……",
    )
    st.markdown('<div class="af-or"><span>或上传图片 / 文件</span></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "上传图片或文件",
        type=UPLOAD_TYPES,
        accept_multiple_files=False,
        label_visibility="collapsed",
        help=f"单个文件，最多 {MAX_FILE_MB} MB。支持 {SUPPORTED_LABEL}。",
    )
    st.markdown(
        f'<p class="af-helper">文字最多 {MAX_PASTED_CHARS:,} 字符；支持图片、PDF、Word、'
        f"Excel 和文本文件，单个文件最多 {MAX_FILE_MB} MB。<br>"
        "文件与文字同时提供时会合并分析；均只在本机解析，输入不会写入项目文件。</p>",
        unsafe_allow_html=True,
    )
else:
    sample_active = bool(st.session_state.get("voice_use_sample"))
    if sample_active:
        st.markdown('<span class="af-label">示例对话（虚构合成）</span>', unsafe_allow_html=True)
        if AUDIO_SAMPLE_PATH.is_file():
            sample_bytes = AUDIO_SAMPLE_PATH.read_bytes()
            st.audio(sample_bytes, format="audio/wav")
            st.markdown(
                '<p class="af-helper">已加载约 49 秒的虚构双人对话；点击下方'
                "“转写并分析示例对话”即可直接分析，无需上传。<br>"
                "这是合成语音，角色标注是脚本设定，系统不会自动识别说话人。</p>",
                unsafe_allow_html=True,
            )
            audio_bytes = sample_bytes
            audio_name = "示例对话（合成）.wav"
            if st.button("清除示例", key="clear_voice_sample"):
                st.session_state["voice_use_sample"] = False
                st.session_state["analysis"] = None
                st.rerun()
        else:
            st.error("示例对话文件缺失，请改用麦克风录音或上传音频。")
            if st.button("清除示例", key="clear_voice_sample_missing"):
                st.session_state["voice_use_sample"] = False
                st.session_state["analysis"] = None
                st.rerun()
    else:
        st.markdown('<span class="af-label">输入一段两个人的对话音频</span>', unsafe_allow_html=True)
        voice_source = st.segmented_control(
            "音频来源",
            ["麦克风录音", "上传音频"],
            key="voice_source",
            label_visibility="collapsed",
        ) or "麦克风录音"
        if voice_source == "麦克风录音":
            voice_audio = st.audio_input(
                "录制对话（点击开始，再次点击停止）",
                sample_rate=16000,
                key="voice_recording",
            )
        else:
            st.markdown('<span class="af-label">上传对话音频</span>', unsafe_allow_html=True)
            voice_audio = st.file_uploader(
                "上传对话音频",
                type=AUDIO_UPLOAD_TYPES,
                accept_multiple_files=False,
                label_visibility="collapsed",
                key="voice_upload",
                help=f"单个音频，最多 {MAX_AUDIO_MB} MB。支持 {SUPPORTED_AUDIO_LABEL}。",
            )
            if voice_audio is not None:
                st.audio(voice_audio.getvalue(), format=_audio_mime(voice_audio.name))
        st.markdown(
            f'<p class="af-helper">推荐把设备放在两人附近再开始录音，也可以上传已有通话录音。'
            f"单个音频不超过 {_esc(AUDIO_LIMIT_LABEL)}，支持 {_esc(SUPPORTED_AUDIO_LABEL)}。<br>"
            "语音转写和分析只在本机完成，不调用在线语音识别；请确认已获得录音各方同意。"
            "当前按整段对话判断，系统不会自动确认说话人身份。</p>",
            unsafe_allow_html=True,
        )
        if voice_audio is not None:
            audio_bytes = voice_audio.getvalue()
            audio_name = getattr(voice_audio, "name", None) or "语音对话.wav"
            if not Path(audio_name).suffix:
                audio_name += ".wav"

audio_token = _audio_token(audio_name, audio_bytes) if input_mode_ui == "voice" else ""
signature = _current_signature(
    message,
    uploaded_file,
    mode,
    input_mode=input_mode_ui,
    audio_token=audio_token,
)
if input_mode_ui == "voice":
    submit_label = (
        "转写并分析示例对话"
        if st.session_state.get("voice_use_sample")
        else "转写并分析对话"
    )
else:
    submit_label = "生成分析报告"
previous_analysis = st.session_state.get("analysis")
if previous_analysis is not None and previous_analysis.get("signature") != signature:
    st.session_state["analysis"] = None
    previous_analysis = None
    if audio_bytes or message.strip() or uploaded_file is not None:
        st.caption(f"输入内容已修改，请重新点击“{submit_label}”。")

action_col, example_col = st.columns([3, 1.25], vertical_alignment="center")
with action_col:
    detect_clicked = st.button(submit_label, type="primary", key="detect_button")
with example_col:
    if input_mode_ui == "voice":
        with st.popover("示例录音"):
            st.caption("虚构合成对话，仅用于演示。")
            if AUDIO_SAMPLE_PATH.is_file():
                st.button(
                    "使用示例对话",
                    key="use_sample_audio",
                    on_click=_use_sample_audio,
                )
                st.caption("点击后可直接分析示例，无需上传。")
                st.download_button(
                    "下载示例 WAV",
                    data=AUDIO_SAMPLE_PATH.read_bytes(),
                    file_name="诈骗对话示例.wav",
                    mime="audio/wav",
                    key="download_audio_sample",
                )
                st.caption("也可以下载后把音频来源切换为“上传音频”再上传。")
            else:
                st.caption("示例录音文件不存在。")
    else:
        with st.popover("填入示例"):
            st.caption("以下均为虚构文本，仅用于演示。")
            st.button(
                "客服消息示例",
                key="example_customer",
                on_click=_fill_example,
                args=(EXAMPLES["customer_service"],),
            )
            st.button(
                "普通课程通知示例",
                key="example_notice",
                on_click=_fill_example,
                args=(EXAMPLES["course_notice"],),
            )

if detect_clicked:
    if input_mode_ui == "voice":
        if not audio_bytes:
            st.session_state["analysis"] = None
            st.error("请先录制一段对话，或选择上传音频文件。")
        else:
            try:
                with st.spinner("正在本地转写语音并生成分析报告…"):
                    speech = transcribe_audio(audio_name or "语音对话.wav", audio_bytes)
                    comparison, report = _analyze_models(speech.text, mode)
                    st.session_state["analysis"] = {
                        "signature": signature,
                        "report": report,
                        "comparison": comparison if mode == "both" else None,
                        "extraction": None,
                        "input_mode": "voice",
                        "file_name": audio_name,
                        "speech": speech,
                    }
            except SpeechError as exc:
                st.session_state["analysis"] = None
                st.error(str(exc))
            except (AnalysisError, ValueError) as exc:
                st.session_state["analysis"] = None
                st.error(str(exc))
            except (BertInferenceError, FileNotFoundError) as exc:
                st.session_state["analysis"] = None
                st.error(str(exc))
            except Exception:
                st.session_state["analysis"] = None
                st.error("语音分析时出现异常，请稍后重试。若持续失败，请检查模型与语音识别依赖。")
    else:
        if not message.strip() and uploaded_file is None:
            st.session_state["analysis"] = None
            st.error("请先粘贴文字或上传一个图片/文件。")
        else:
            extraction = None
            extraction_failed = False
            try:
                with st.spinner("正在提取文字并生成分析报告…"):
                    if uploaded_file is not None:
                        try:
                            extraction = extract_file(uploaded_file.name, uploaded_file.getvalue())
                        except FileExtractionError as exc:
                            extraction_failed = True
                            st.error(str(exc))
                    if not extraction_failed:
                        parts: list[str] = []
                        if extraction is not None:
                            parts.append(extraction.text)
                        if message.strip():
                            if extraction is None:
                                parts.append(message.strip())
                            else:
                                parts.append("【补充文字】\n" + message.strip())
                        analysis_text = "\n\n".join(parts).strip()
                        if not analysis_text:
                            raise AnalysisError("没有可分析的文字，请检查文件或输入内容。")
                        comparison, report = _analyze_models(analysis_text, mode)
                        content_mode = (
                            "file+text" if extraction is not None and message.strip()
                            else "file" if extraction is not None
                            else "text"
                        )
                        st.session_state["analysis"] = {
                            "signature": signature,
                            "report": report,
                            "comparison": comparison if mode == "both" else None,
                            "extraction": extraction,
                            "input_mode": content_mode,
                            "file_name": uploaded_file.name if uploaded_file is not None else None,
                        }
            except FileExtractionError as exc:
                extraction_failed = True
                st.session_state["analysis"] = None
                st.error(str(exc))
            except (AnalysisError, ValueError) as exc:
                st.session_state["analysis"] = None
                if not extraction_failed:
                    st.error(str(exc))
            except (BertInferenceError, FileNotFoundError) as exc:
                st.session_state["analysis"] = None
                st.error(str(exc))
            except Exception:
                st.session_state["analysis"] = None
                st.error("分析时出现异常，请稍后重试。若持续失败，请检查模型与 OCR 依赖。")

analysis = st.session_state.get("analysis")
if analysis is not None:
    _render_report(
        analysis["report"],
        analysis["extraction"],
        analysis["input_mode"],
        analysis["file_name"],
        analysis.get("comparison"),
        analysis.get("speech"),
    )
