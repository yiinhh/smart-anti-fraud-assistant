"""Re-run only logistic regression on cleaned training data; compare on unchanged validation only."""
from pathlib import Path
import csv
import hashlib
import json
import time
from datetime import datetime

import joblib
import sklearn
from train_models import (
    ROOT, DATA, MODELS, OUTPUTS, SEED, VEC_ARGS, TfidfVectorizer,
    read_split, scores, choose_threshold, metrics, candidate_configs,
    load_model, predict,
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    start = time.perf_counter()
    baseline_path = OUTPUTS / "model_metrics.json"
    bert_path = OUTPUTS / "bert" / "20261221_080426_full" / "run_summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    bert = json.loads(bert_path.read_text(encoding="utf-8"))
    train_path, val_path = DATA / "train_cleaned.csv", DATA / "eval.csv"
    train_hash, val_hash = sha(train_path), sha(val_path)
    assert sha(DATA / "train.csv") == baseline["dataset_sha256"]["train"]
    assert val_hash == baseline["dataset_sha256"]["eval"] == bert["validation_sha256"]
    assert train_hash == bert["train_sha256"]
    assert sklearn.__version__ == baseline["sklearn_version"], "Different sklearn version"
    assert bert["status"] == "passed" and bert["mode"] == "full"
    assert bert["test_set_used"] is False
    train, val, original = read_split("train_cleaned"), read_split("eval"), read_split("train")
    assert len(train) == bert["train_rows"] == 18271
    assert len(val) == baseline["sizes"]["eval"] == bert["eval_rows"] == 2975
    assert set(train.group_id) <= set(original.group_id)
    assert not (set(train.group_id) & set(val.group_id))
    original_model = MODELS / "logistic_regression.joblib"
    # Track all existing baseline artifacts and the BERT checkpoint.
    protected = [baseline_path, bert_path, *MODELS.glob("*.joblib"),
                 *(MODELS / "bert" / bert["run_id"]).glob("*")]
    protected = {p: sha(p) for p in protected if p.is_file()}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_cleaned_logreg"
    output = OUTPUTS / run_id
    model_dir = MODELS / run_id
    output.mkdir(exist_ok=False)
    model_dir.mkdir(exist_ok=False)
    y_train, y_val = train.label.to_numpy(), val.label.to_numpy()
    vectorizer = TfidfVectorizer(**VEC_ARGS)
    t0 = time.perf_counter()
    x_train = vectorizer.fit_transform(train.text)
    x_val = vectorizer.transform(val.text)
    vectorizer_seconds = time.perf_counter() - t0
    print(f"Train: {x_train.shape}, validation: {x_val.shape}, vectorizing {vectorizer_seconds:.1f}s", flush=True)
    trials, best = [], None
    for params, estimator, kind in candidate_configs()["logistic_regression"]:
        t0 = time.perf_counter()
        estimator.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - t0
        sc = scores(estimator, x_val, kind)
        threshold = choose_threshold(y_val, sc)
        m = metrics(y_val, sc, threshold)
        trial = dict(params=params, score_type=kind, threshold=threshold, fit_seconds=fit_seconds, validation=m)
        trials.append(trial)
        key = (m["f1"], m["recall"], m["pr_auc"])
        if best is None or key > best[0]:
            best = (key, trial, estimator)
        print(f"{params}: F1={m['f1']:.6f} Recall={m['recall']:.6f} fit={fit_seconds:.1f}s", flush=True)
    _, trial, estimator = best
    bundle = dict(artifact_version=1, model_name="logistic_regression", vectorizer=vectorizer,
                  classifier=estimator, threshold=trial["threshold"], score_type=trial["score_type"],
                  params=trial["params"], sklearn_version=sklearn.__version__)
    artifact = model_dir / "logistic_regression_cleaned.joblib"
    joblib.dump(bundle, artifact, compress=3)
    loaded = joblib.load(artifact)
    assert metrics(y_val, scores(loaded["classifier"], loaded["vectorizer"].transform(val.text),
                                   loaded["score_type"]), loaded["threshold"]) == trial["validation"]
    # Reproduce historical baseline from its frozen checkpoint on this same validation file.
    old = joblib.load(original_model)
    old_m = metrics(y_val, scores(old["classifier"], old["vectorizer"].transform(val.text),
                                  old["score_type"]), old["threshold"])
    assert all(abs(old_m[k] - v) < 1e-10 for k,v in baseline["final"]["logistic_regression"]["validation"].items())
    rows = [
        dict(model="original_logistic_regression", train_rows=len(original), threshold=old["threshold"], **old_m),
        dict(model="cleaned_logistic_regression", train_rows=len(train), threshold=trial["threshold"], **trial["validation"]),
        dict(model="bert_cleaned", train_rows=bert["train_rows"], threshold=bert["best_validation"]["threshold"],
             **bert["best_validation"]["metrics"]),
    ]
    for p,h in protected.items():
        assert sha(p) == h, f"Existing artifact changed: {p}"
    assert sha(train_path) == train_hash and sha(val_path) == val_hash
    comparison = output / "validation_comparison.csv"
    with comparison.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = dict(status="passed", run_id=run_id, train_rows=len(train), validation_rows=len(val),
                   original_train_rows=len(original), train_sha256=train_hash, validation_sha256=val_hash,
                   sklearn_version=sklearn.__version__, random_seed=SEED, vectorizer=baseline["vectorizer"],
                   feature_count=x_train.shape[1], vectorizer_seconds=vectorizer_seconds,
                   selection_rule=baseline["selection_rule"], threshold_rule=baseline["threshold_rule"],
                   trials=trials, selected=trial, comparison=rows,
                   model_path=str(artifact.relative_to(ROOT)), artifact_sha256=sha(artifact),
                   baseline_model_sha256=protected[original_model], bert_run_id=bert["run_id"],
                   original_artifacts_preserved=True, test_set_used=False,
                   evaluation_limit="Validation model selection scores are not independent test estimates. BERT metrics from recorded best validation checkpoint.",
                   elapsed_seconds=time.perf_counter()-start)
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
