"""Evaluate frozen models on the original held-out split and reviewed diagnostic split."""
from pathlib import Path
import json
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from train_bert import ROOT, DATA, OUT, MODELS, calc, read_labels, sha

RUN = "20261221_080426_full"
LR_RUN = "20261221_100311_cleaned_logreg"
OUTPUT = OUT / "final_evaluation"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metric(frame, scores, threshold):
    y = frame.label.astype(int).to_numpy()
    result = calc(y, scores, threshold)
    result["roc_auc"] = float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None
    result["false_positive_rate"] = result["fp"] / (result["fp"] + result["tn"])
    return result


def bert_scores(frame, model_dir, max_length, precision):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    assert model.config.label2id["suspected_fraud"] == 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if device.type == "cpu":
        torch.set_num_threads(4)
    dtype = torch.bfloat16 if precision == "torch.bfloat16" else torch.float16
    scores = []
    truncated = 0
    texts = frame.text.tolist()
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch_text = texts[start:start + 16]
            encoded = tokenizer(batch_text, padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
            truncated += sum(len(ids) > max_length for ids in tokenizer(batch_text, verbose=False)["input_ids"])
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
            scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            if start % 512 == 0:
                print(f"BERT {start + len(batch_text)}/{len(texts)}", flush=True)
    return np.asarray(scores), str(device), truncated


def main():
    original_path = DATA / "review_backup" / "test_original.csv"
    reviewed_path = DATA / "test.csv"
    baseline = load_json(OUT / "model_metrics.json")
    review = load_json(DATA / "manual_review_report.json")
    bert = load_json(OUT / "bert" / RUN / "run_summary.json")
    lr = load_json(OUT / LR_RUN / "run_summary.json")
    model_dir = MODELS / "bert" / RUN
    threshold = load_json(model_dir / "fraud_threshold.json")
    assert sha(original_path) == baseline["dataset_sha256"]["test"] == review["source_file_sha256"]
    assert sha(reviewed_path) == review["reviewed_test_sha256"]
    assert sha(DATA / "train_cleaned.csv") == bert["train_sha256"] == lr["train_sha256"]
    assert sha(DATA / "eval.csv") == bert["validation_sha256"] == lr["validation_sha256"]
    assert sha(DATA / "train.csv") == baseline["dataset_sha256"]["train"]
    assert not bert["test_set_used"] and not lr["test_set_used"]
    assert threshold["threshold"] == bert["best_validation"]["threshold"]
    assert threshold["selected_epoch"] == bert["best_validation"]["epoch"]
    original, reviewed = read_labels(original_path), read_labels(reviewed_path)
    for split in ("train", "train_cleaned", "eval"):
        assert not set(original.group_id) & set(read_labels(DATA / (split + ".csv")).group_id)
    original_index = original.set_index("group_id")
    reviewed_index = reviewed.set_index("group_id")
    assert set(reviewed_index.index) <= set(original_index.index)
    assert reviewed_index.text.equals(original_index.loc[reviewed_index.index, "text"])
    assert len(original) == review["original_test_rows"] and len(reviewed) == review["reviewed_test_rows"]
    values = {}
    models = {}
    for name, path in {
        "multinomial_nb": MODELS / "multinomial_nb.joblib",
        "logistic_regression": MODELS / "logistic_regression.joblib",
        "linear_svm": MODELS / "linear_svm.joblib",
        "logistic_regression_cleaned": ROOT / lr["model_path"],
    }.items():
        if name.endswith("_cleaned"):
            assert sha(path) == lr["artifact_sha256"]
        bundle = joblib.load(path)
        classifier = bundle["classifier"]
        x = bundle["vectorizer"].transform(original.text)
        score = classifier.decision_function(x) if bundle["score_type"] == "decision_score" else classifier.predict_proba(x)[:, 1]
        values[name] = score
        models[name] = {"threshold": float(bundle["threshold"]), "sha256": sha(path),
                        "train_rows": lr["train_rows"] if name.endswith("_cleaned") else baseline["sizes"]["train"]}
    score, device, truncated = bert_scores(original, model_dir, bert["max_length"], bert["mixed_precision"])
    values["bert"] = score
    models["bert"] = {"threshold": threshold["threshold"], "train_rows": bert["train_rows"],
                      "selected_epoch": threshold["selected_epoch"], "max_length": bert["max_length"],
                      "checkpoint_sha256": sha(model_dir / "model.safetensors"), "device": device,
                      "inference_precision": bert["mixed_precision"] if device == "cuda" else "float32",
                      "truncated_rows": truncated}
    predictions = pd.DataFrame(values, index=original.group_id)
    summary = {"models": models, "datasets": {}, "evaluation_limit": "Original split was held out from fitting and threshold selection, but previously inspected during baseline error review and training audit work. Reviewed diagnostic labels were selected using model errors; neither is a fresh blind test."}
    OUTPUT.mkdir(exist_ok=True)
    for name, frame, path in (("original", original, original_path), ("reviewed_diagnostic", reviewed, reviewed_path)):
        indexed = predictions.loc[frame.group_id]
        data = {"rows": len(frame), "sha256": sha(path), "metrics": {}}
        for model_name, score_column in indexed.items():
            t = models[model_name]["threshold"]
            assert np.isfinite(score_column).all()
            data["metrics"][model_name] = metric(frame, score_column.to_numpy(), t)
        result = frame[["group_id", "label"]].copy()
        for model_name in values:
            result[model_name + "_score"] = indexed[model_name].to_numpy()
            result[model_name + "_prediction"] = (indexed[model_name].to_numpy() >= models[model_name]["threshold"]).astype(int)
        result.to_csv(OUTPUT / (name + "_predictions.csv"), index=False, encoding="utf-8-sig")
        summary["datasets"][name] = data
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
