import json
import subprocess
from types import SimpleNamespace

import pytest

from src import bert_predict
from src.analysis import analyze_text


def test_bert_batch_keeps_own_threshold_and_raw_score(monkeypatch):
    monkeypatch.setattr(bert_predict, "_model_threshold", lambda: 0.04778)
    def fake_run(args, **kwargs):
        assert len(json.loads(kwargs["input"])) == 3
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(stdout=json.dumps([0.06, 0.01, None]))
    monkeypatch.setattr(bert_predict.subprocess, "run", fake_run)
    results = bert_predict.predict_bert_batch(["请转账。", "今天开会。", "。"])
    assert results[0]["label"] == "suspected_fraud"
    assert results[1]["label"] == "normal"
    assert results[0]["threshold"] == 0.04778
    assert results[0]["probability"] is None
    assert results[0]["model_name"] == "bert"
    assert results[2] is None


def test_bert_worker_timeout_is_explicit(monkeypatch):
    monkeypatch.setattr(bert_predict, "_model_threshold", lambda: 0.05)
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("bert", 300)
    monkeypatch.setattr(bert_predict.subprocess, "run", timeout)
    with pytest.raises(bert_predict.BertInferenceError, match="超时"):
        bert_predict.predict_bert_batch(["测试。"])


def test_document_batch_prediction_uses_all_chunks():
    calls = []
    def batch(chunks):
        calls.append(chunks)
        return [dict(label="suspected_fraud" if "验证码" in c else "normal",
                     score=0.8 if "验证码" in c else 0.01, threshold=0.05,
                     probability=None, probability_threshold=None,
                     model_name="bert", score_type="uncalibrated_probability") for c in chunks]
    report = analyze_text("普通通知。" * 180 + "请提供验证码。", batch_predict=batch)
    assert len(calls) == 1 and len(calls[0]) > 1
    assert report.label == "suspected_fraud"
    assert report.peak_chunk.score == 0.8
    assert report.probability is None
