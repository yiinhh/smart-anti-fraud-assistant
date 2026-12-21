"""The deterministic official-source layer must stay auditable and predictable."""
from src.official_sources import (
    RISK_RULES,
    SOURCES,
    find_risk_matches,
    sources_for_matches,
)


def test_all_rules_have_official_sources_and_quotes():
    assert len({rule.key for rule in RISK_RULES}) == len(RISK_RULES)
    for rule in RISK_RULES:
        source = SOURCES[rule.source_key]
        assert source.url.startswith(("http://", "https://"))
        assert ".gov.cn" in source.url or "12321.cn" in source.url
        assert rule.official_quote.strip()
        assert rule.title.strip()
        assert rule.severity in (1, 2, 3)


def test_known_fraud_message_matches_expected_rules():
    text = (
        "您好，我是平台客服。系统显示您的账户存在异常，"
        "请先向安全账户转账验证，并把收到的验证码告诉我。"
    )
    keys = {match.rule.key for match in find_risk_matches(text)}
    assert {"fake_customer_service", "safe_account", "verification_code_request"} <= keys


def test_normal_text_has_no_findings():
    text = "明天上午九点在302教室上人工智能导论课，请带好笔记本。"
    assert find_risk_matches(text) == []


def test_negated_advice_does_not_become_a_finding_but_does_not_hide_a_later_request():
    advice = "请不要点击陌生链接，不要共享屏幕，不要把验证码告诉别人。"
    assert find_risk_matches(advice) == []

    mixed = "不要告诉家人，请把收到的验证码发给我。"
    keys = {match.rule.key for match in find_risk_matches(mixed)}
    assert "verification_code_request" in keys


def test_sources_for_matches_are_unique_and_return_source_objects():
    text = "请向安全账户转账，并把验证码告诉我。"
    matches = find_risk_matches(text)
    sources = sources_for_matches(matches)
    assert len({source.key for source in sources}) == len(sources)
    assert all(source.key in SOURCES for source in sources)
