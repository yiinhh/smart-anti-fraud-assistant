"""Train-only backend; frontend imports this module without training or network calls."""
from __future__ import annotations

from pathlib import Path
import re

import joblib
import numpy as np

from scripts.clean_data import clean_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "best_model.joblib"
MAX_INPUT_CHARS = 2000


def load_model(path=None):
    """Load only a trusted locally trained artifact. No network or user-input log."""
    path = Path(path) if path is not None else DEFAULT_MODEL
    if not path.is_file():
        raise FileNotFoundError(f"Model is missing: {path}. Run scripts/train_models.py first.")
    bundle = joblib.load(path)
    required = {"artifact_version", "vectorizer", "classifier", "threshold", "score_type", "model_name"}
    if not isinstance(bundle, dict) or not required.issubset(bundle) or bundle["artifact_version"] != 1:
        raise ValueError("Unsupported model artifact; retrain with the current repository version.")
    return bundle


def _score(bundle, x):
    estimator = bundle["classifier"]
    if bundle["score_type"] == "decision_score":
        return estimator.decision_function(x)
    return estimator.predict_proba(x)[:, list(estimator.classes_).index(1)]


def _calibrated_probability(bundle, score):
    """Map a frozen model score to a validation-calibrated fraud probability.

    The mapping is fitted on the validation split only and shipped inside the
    artifact. Older artifacts without a calibrator remain readable, but expose
    no probability instead of mislabelling their raw score as one.
    """
    calibrator = bundle.get("calibrator")
    if calibrator is None or not hasattr(calibrator, "predict_proba"):
        return None
    try:
        classes = [int(c) for c in calibrator.classes_]
        if 1 not in classes:
            return None
        column = classes.index(1)
        return float(calibrator.predict_proba(np.asarray([[score]], dtype=float))[0, column])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _feature_weights(estimator):
    if hasattr(estimator, "coef_"):
        return np.asarray(estimator.coef_[0])
    if hasattr(estimator, "feature_log_prob_"):
        return estimator.feature_log_prob_[1] - estimator.feature_log_prob_[0]
    return None


def _evidence(bundle, x, fraud, limit=5):
    weights = _feature_weights(bundle["classifier"])
    if weights is None or not x.nnz:
        return []
    vals = x.data * weights[x.indices]
    order = np.argsort(-vals if fraud else vals)
    terms = bundle["vectorizer"].get_feature_names_out()
    result = []
    # Only short CJK fragments from the current masked input, no raw contact details.
    for pos in order:
        value = float(vals[pos])
        if (fraud and value <= 0) or (not fraud and value >= 0):
            break
        feature = str(terms[x.indices[pos]])
        if not re.fullmatch(r"[\u4e00-\u9fff]{2,4}", feature):
            continue
        if any(feature in e["feature"] or e["feature"] in feature for e in result):
            continue
        result.append({"feature": feature, "contribution": value,
                       "direction": "suspected_fraud" if value > 0 else "normal"})
        if len(result) >= limit:
            break
    return result


def predict(text, model):
    """Predict fraud vs normal with the validation-selected threshold.

    ``score`` keeps the original model semantics (``score_type`` describes it).
    When the artifact has a validation-fitted calibrator, ``probability`` is the
    calibrated fraud-class probability and ``probability_threshold`` is the
    calibrated equivalent of the frozen score threshold. Without a calibrator
    those fields are ``None``; callers must not relabel raw scores as probabilities.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空中文文本。")
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f"文本过长，请分段输入（每段不超过 {MAX_INPUT_CHARS} 个字符）。")
    cleaned, _ = clean_text(text)
    meaningful = re.sub(r"<(?:SPEAKER_\d+|EMAIL|URL|ID|PHONE|NUMBER)>", "", cleaned)
    if not any(c.isalnum() for c in meaningful):
        raise ValueError("文本缺少可分析的内容。")
    x = model["vectorizer"].transform([cleaned])
    if not x.nnz:
        raise ValueError("输入内容不包含模型已学习的特征，请提供更完整的中文文本。")
    score = float(_score(model, x)[0])
    threshold = float(model["threshold"])
    fraud = score >= threshold
    probability = _calibrated_probability(model, score)
    probability_threshold = _calibrated_probability(model, threshold) if probability is not None else None
    notice = "仅为模型风险提示，不能认定诈骗或保证安全；请通过官方渠道独立核实。"
    if len(cleaned) <= 50:
        notice += " 当前文本较短，模型对此类样本的识别能力有限，请提供完整上下文。"
    return {"label": "suspected_fraud" if fraud else "normal",
            "score": score, "score_type": model["score_type"], "threshold": threshold,
            "probability": probability,
            "probability_threshold": probability_threshold,
            "probability_type": "calibrated_probability" if probability is not None else None,
            "model_name": model["model_name"], "evidence": _evidence(model, x, fraud),
            "notice": notice}

