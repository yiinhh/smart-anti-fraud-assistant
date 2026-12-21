"""Fit TF-IDF on train only, tune three model families on eval, then test frozen choices."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict import load_model, predict

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SEED = 42
VEC_ARGS = dict(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=150000,
                sublinear_tf=True, norm="l2", lowercase=True, dtype=np.float64)


def read_split(name):
    p = DATA / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"Missing {p.name}; run scripts/clean_data.py first.")
    d = pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)
    if not {"text", "label", "group_id"}.issubset(d.columns):
        raise ValueError(f"Incorrect CSV schema: {p.name}")
    if d.empty or d.text.str.strip().eq("").any() or not set(d.label).issubset({0, 1}) or d.label.nunique() != 2:
        raise ValueError(f"Invalid rows or labels: {p.name}")
    if d.group_id.duplicated().any():
        raise ValueError(f"Duplicate group IDs: {p.name}")
    return d


def scores(model, x, kind):
    return model.decision_function(x) if kind == "decision_score" else model.predict_proba(x)[:, 1]


def choose_threshold(y, s):
    precision, recall, thresholds = precision_recall_curve(y, s)
    p, r = precision[:-1], recall[:-1]
    values = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=(p+r)>0)
    # First maximize validation fraud-class F1; break ties by recall, then lower threshold.
    idx = max(range(len(thresholds)), key=lambda i: (round(float(values[i]), 12), float(r[i]), -float(thresholds[i])))
    return float(thresholds[idx])


def metrics(y, s, threshold):
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                pr_auc=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)),
                false_positive_rate=fp/(fp+tn), tn=tn, fp=fp, fn=fn, tp=tp)


def fit_calibrator(y_true, validation_scores):
    """Fit one-dimensional sigmoid calibration on validation scores only."""
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(np.asarray(validation_scores, dtype=float).reshape(-1, 1), y_true)
    return calibrator


def calibrated_probabilities(calibrator, scores):
    scores = np.asarray(scores, dtype=float).reshape(-1, 1)
    classes = [int(c) for c in calibrator.classes_]
    if 1 not in classes:
        raise ValueError("Calibrator does not contain the fraud class.")
    return calibrator.predict_proba(scores)[:, classes.index(1)]


def probability_scores(y_true, probabilities):
    """Brier and log-loss for the calibrated fraud probabilities."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    return dict(test_brier=float(np.mean((p - y) ** 2)),
                test_log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def candidate_configs():
    return {
        "multinomial_nb": [(dict(alpha=a), MultinomialNB(alpha=a), "uncalibrated_probability") for a in (0.1, 0.5, 1.0)],
        "logistic_regression": [(dict(C=c), LogisticRegression(C=c, max_iter=1000, solver="liblinear",
                                        random_state=SEED), "uncalibrated_probability") for c in (0.2, 1.0, 5.0)],
        "linear_svm": [(dict(C=c), LinearSVC(C=c, dual="auto", max_iter=10000,
                                        random_state=SEED), "decision_score") for c in (0.2, 1.0, 5.0)],
    }


def save_figures(final, y_test, test_scores):
    names = list(final)
    short = ["NB", "LogReg", "Linear SVM"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(names))
    for i, key in enumerate(("precision", "recall", "f1")):
        bars = ax.bar(x+(i-1)*.24, [final[n]["test"][key] for n in names], .24, label=key.title())
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(x, short)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Held-out test performance (fraud positive class)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "model_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), constrained_layout=True)
    vmax = max(max(final[n]["test"][k] for k in ("tn","fp","fn","tp")) for n in names)
    for ax, n, title in zip(axes, names, short):
        m = final[n]["test"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=14,
                        color="white" if cm[i,j]>vmax/2 else "#111827")
        ax.set_xticks([0,1], ["Normal", "Fraud"])
        ax.set_yticks([0,1], ["Normal", "Fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    fig.savefig(OUTPUTS / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for n, title in zip(names, short):
        p, r, _ = precision_recall_curve(y_test, test_scores[n])
        ax.plot(r, p, label=f"{title} AP={final[n]['test']['pr_auc']:.3f}")
    ax.axhline(np.mean(y_test), color="gray", linestyle="--", label="Positive prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1.01), ylim=(0,1.05), title="Held-out precision-recall curves")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "precision_recall_curves.png", dpi=180)
    plt.close(fig)


def main():
    start = time.perf_counter()
    MODELS.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    train, val = read_split("train"), read_split("eval")
    if set(train.group_id) & set(val.group_id):
        raise ValueError("Train/validation overlap detected.")
    y_train, y_val = train.label.to_numpy(), val.label.to_numpy()
    vectorizer = TfidfVectorizer(**VEC_ARGS)
    t0 = time.perf_counter()
    x_train = vectorizer.fit_transform(train.text)
    x_val = vectorizer.transform(val.text)
    vectorizer_seconds = time.perf_counter()-t0
    print(f"Train matrix: {x_train.shape}; features: {len(vectorizer.vocabulary_)}; vectorizing {vectorizer_seconds:.1f}s", flush=True)
    all_trials, chosen = [], {}
    for name, configs in candidate_configs().items():
        best = None
        for params, estimator, kind in configs:
            t0 = time.perf_counter()
            estimator.fit(x_train, y_train)
            fit_seconds = time.perf_counter()-t0
            sc = scores(estimator, x_val, kind)
            threshold = choose_threshold(y_val, sc)
            val_metrics = metrics(y_val, sc, threshold)
            trial = dict(model=name, params=params, score_type=kind, threshold=threshold,
                         fit_seconds=fit_seconds, validation=val_metrics)
            all_trials.append(trial)
            key = (val_metrics["f1"],val_metrics["recall"],val_metrics["pr_auc"])
            if best is None or key > best[0]:
                best = (key, trial, estimator)
            print(f"{name} {params}: validation F1={val_metrics['f1']:.4f}, recall={val_metrics['recall']:.4f}, fit={fit_seconds:.1f}s", flush=True)
        chosen[name] = best
    winner = max(chosen, key=lambda n: chosen[n][0])
    print(f"Frozen best model by validation F1: {winner}", flush=True)

    # Calibrate only after each family's model and threshold are frozen. The
    # sigmoid is fitted on validation scores; the test split remains untouched.
    calibrators = {}
    for name, (_, trial, estimator) in chosen.items():
        validation_scores = scores(estimator, x_val, trial["score_type"])
        calibrator = fit_calibrator(y_val, validation_scores)
        probability_threshold = float(calibrated_probabilities(calibrator, [trial["threshold"]])[0])
        calibrators[name] = (calibrator, probability_threshold)
        print(f"{name}: calibration fitted on {len(y_val)} validation rows; "
              f"probability threshold={probability_threshold:.6f}", flush=True)

    # Test data are loaded only after every model family, threshold, calibration
    # mapping and winner have been frozen.
    test = read_split("test")
    if set(test.group_id) & (set(train.group_id) | set(val.group_id)):
        raise ValueError("Test group overlap detected.")
    y_test = test.label.to_numpy()
    x_test = vectorizer.transform(test.text)
    final, test_scores = {}, {}
    for name, (_, trial, estimator) in chosen.items():
        t0 = time.perf_counter()
        sc = scores(estimator, x_test, trial["score_type"])
        infer_seconds = time.perf_counter()-t0
        test_scores[name] = sc
        mm = metrics(y_test, sc, trial["threshold"])
        calibrator, probability_threshold = calibrators[name]
        probability_test = calibrated_probabilities(calibrator, sc)
        probability_metrics = probability_scores(y_test, probability_test)
        final[name] = {**trial, "test": mm, "test_score_seconds": infer_seconds,
                       "probability": {"threshold": probability_threshold,
                                       "fit_split": "eval",
                                       "method": "sigmoid calibration on frozen scores",
                                       **probability_metrics}}
        payload = {"artifact_version": 1, "model_name": name, "vectorizer": vectorizer,
                   "classifier": estimator, "threshold": trial["threshold"], "score_type": trial["score_type"],
                   "calibrator": calibrator, "probability_threshold": probability_threshold,
                   "params": trial["params"], "sklearn_version": sklearn.__version__}
        joblib.dump(payload, MODELS / f"{name}.joblib", compress=3)
        if name == winner:
            joblib.dump(payload, MODELS / "best_model.joblib", compress=3)
        print(f"{name}: TEST F1={mm['f1']:.4f}, recall={mm['recall']:.4f}, precision={mm['precision']:.4f}, "
              f"Brier={probability_metrics['test_brier']:.4f}, "
              f"log-loss={probability_metrics['test_log_loss']:.4f}", flush=True)
    # Smoke test a neutral fabricated message without logging its content.
    bundle = load_model()
    pred = predict("请确认明天课程的教室和上课时间。", bundle)
    assert pred["label"] in ("normal","suspected_fraud") and isinstance(pred["score"], float)
    assert 0 <= pred["probability"] <= 1 and isinstance(pred["probability"], float)
    # Descriptive diagnostic only; no model or threshold changes after looking at test.
    lengths = test.text.str.len().to_numpy()
    length_breakdown = {}
    for key, mask in (("<=50", lengths <= 50), ("51-100", (lengths > 50) & (lengths <= 100)),
                      ("101-200", (lengths > 100) & (lengths <= 200)), (">200", lengths > 200)):
        length_breakdown[key] = {"rows": int(mask.sum()),
            **(metrics(y_test[mask], test_scores[winner][mask], final[winner]["threshold"])
               if len(np.unique(y_test[mask])) == 2 else {})}
    save_figures(final, y_test, test_scores)
    summary = dict(random_seed=SEED, sklearn_version=sklearn.__version__, feature_count=x_train.shape[1],
                   vectorizer={"analyzer":"char","ngram_range":[2,4],"min_df":3,"max_features":150000,
                               "sublinear_tf":True,"norm":"l2","lowercase":True},
                   sizes={"train":len(train),"eval":len(val),"test":len(test)}, vectorizer_seconds=vectorizer_seconds,
                   dataset_sha256={s:hashlib.sha256((DATA/f"{s}.csv").read_bytes()).hexdigest() for s in ("train","eval","test")},
                   selected_model=winner, selection_rule="max validation fraud-class F1; ties recall then AP",
                   threshold_rule="max validation fraud-class F1; ties recall then lower threshold",
                   trials=all_trials, final=final, selected_model_length_breakdown=length_breakdown,
                   zero_feature_test_rows=int(np.sum(x_test.getnnz(axis=1)==0)), total_seconds=time.perf_counter()-start)
    (OUTPUTS / "model_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    with (OUTPUTS / "model_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = ["model","params","score_type","threshold","val_f1","accuracy","precision","recall","f1",
                "macro_f1","pr_auc","roc_auc","false_positive_rate","tn","fp","fn","tp","fit_seconds"]
        out = csv.DictWriter(f, fieldnames=keys)
        out.writeheader()
        for name, v in final.items():
            out.writerow(dict(model=name, params=json.dumps(v["params"]), score_type=v["score_type"],
                              threshold=v["threshold"], val_f1=v["validation"]["f1"],
                              fit_seconds=v["fit_seconds"], **v["test"]))
    print("Training, frozen test evaluation and smoke test complete.", flush=True)


if __name__ == "__main__":
    main()

