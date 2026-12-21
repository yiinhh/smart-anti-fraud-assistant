"""Frontend-facing API tests with a tiny fake instructional dataset."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.predict import predict, load_model, MAX_INPUT_CHARS
from scripts.train_models import choose_threshold, metrics


def bundle():
    v = TfidfVectorizer(analyzer="char", ngram_range=(2, 3))
    x = v.fit_transform(["课程安排正常", "图书馆开放", "风险提示测试", "安全风险案例"])
    m = LogisticRegression(random_state=42).fit(x, [0, 0, 1, 1])
    return {"artifact_version":1, "vectorizer":v, "classifier":m, "threshold":.5,
            "score_type":"uncalibrated_probability", "model_name":"test"}


def test_api_contract():
    result = predict("课程安排正常", bundle())
    assert result["label"] in ("normal","suspected_fraud")
    assert 0 <= result["score"] <= 1
    assert result["score_type"] == "uncalibrated_probability"
    assert result["threshold"] == .5
    assert result["probability"] is None
    assert result["probability_type"] is None
    assert isinstance(result["evidence"], list)


def calibrated_bundle():
    result = bundle()
    calibrator = LogisticRegression().fit(np.array([[0.1], [0.4], [0.6], [0.9]]), [0, 0, 1, 1])
    classes = list(calibrator.classes_)
    result["calibrator"] = calibrator
    result["probability_threshold"] = float(
        calibrator.predict_proba([[0.5]])[0, classes.index(1)]
    )
    return result


def test_calibrated_probability_contract():
    result = predict("课程安排正常", calibrated_bundle())
    assert 0 <= result["probability"] <= 1
    assert result["probability_type"] == "calibrated_probability"
    assert result["probability_threshold"] is not None
    expected = "suspected_fraud" if result["probability"] >= result["probability_threshold"] else "normal"
    assert result["label"] == expected


def test_invalid_inputs(tmp_path):
    b = bundle()
    for text in ("", "   ", "中"*(MAX_INPUT_CHARS+1), "🦕🦕"):
        with pytest.raises(ValueError):
            predict(text,b)
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path/"missing.joblib")


def test_threshold_and_confusion():
    y = np.array([0,0,1,1])
    s = np.array([.1,.3,.6,.8])
    threshold = choose_threshold(y,s)
    assert metrics(y,s,threshold)["f1"] == 1.0
