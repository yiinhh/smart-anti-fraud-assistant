"""Tests for long-text scoring, highlighting and official-source guidance."""
import re

from src.analysis import (
    AnalysisError,
    _normalise_compatibility_ideographs,
    analyze_text,
    build_guidance,
    merged_spans,
    split_text,
)
from src.official_sources import find_risk_matches


def test_split_text_preserves_content_and_limits_chunk_size():
    text = ("这是一段用于测试长文本分段的正常说明。" * 80) + "\n\n" + "最后一段。"
    chunks = split_text(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= 600 for chunk in chunks)
    assert re.sub(r"\s+", "", "".join(chunks)) == re.sub(r"\s+", "", text)


def test_merged_spans_merge_overlaps_and_stay_sorted():
    matches = find_risk_matches(
        "请向安全账户转账验证，并把验证码告诉我，同时遵守官方反诈提醒。"
    )
    spans = merged_spans(matches)
    assert spans == sorted(spans)
    assert all(start < end for start, end in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))


def test_compatibility_radicals_are_normalised_for_pdf_fonts():
    assert _normalise_compatibility_ideographs("⼈⼯智能") == "人工智能"


def test_analyze_text_uses_chunk_max_and_findings(monkeypatch):
    calls = []

    def fake_predict(chunk, model):
        calls.append(chunk)
        risk = "验证码" in chunk
        return {
            "label": "suspected_fraud" if risk else "normal",
            "score": 0.9 if risk else 0.1,
            "score_type": "uncalibrated_probability",
            "threshold": 0.5,
            "probability": 0.95 if risk else 0.05,
            "probability_threshold": 0.5,
            "model_name": "fake",
            "evidence": [],
            "notice": "",
        }

    monkeypatch.setattr("src.analysis.predict", fake_predict)
    text = ("普通说明文字。" * 90) + "请把收到的验证码发给我。"
    report = analyze_text(text, object())
    assert len(report.chunks) > 1
    assert len(calls) == len(report.chunks)
    assert report.label == "suspected_fraud"
    assert report.probability == 0.95
    assert report.peak_chunk.probability == 0.95
    assert "verification_code_request" in {match.rule.key for match in report.findings}


def test_analyze_text_rejects_empty_and_too_long_text():
    try:
        analyze_text("   ", object())
    except AnalysisError:
        pass
    else:
        raise AssertionError("blank text should be rejected")
    try:
        analyze_text("汉" * 100_001, object())
    except AnalysisError:
        pass
    else:
        raise AssertionError("oversized text should be rejected")


def test_guidance_is_based_on_matched_contexts():
    matches = find_risk_matches(
        "我是平台客服，请向安全账户转账验证，并把验证码告诉我。"
    )
    steps = build_guidance(matches)
    assert len(steps) == 4
    assert {step.title for step in steps} == {"先停手", "换渠道核实", "保留证据并举报", "如果已经转账或泄露了验证码/密码"}
    verify_text = " ".join(item.text for item in steps[1].items)
    assert "官方 App" in verify_text
    assert "安全账户" in verify_text
