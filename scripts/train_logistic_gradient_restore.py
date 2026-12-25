"""Nested, stratified restoration of targeted removed rows, validation only."""
import csv
import hashlib
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
import sklearn
from train_models import ROOT, DATA, MODELS, OUTPUTS, SEED, read_split
from train_logistic_cleaned import sha
from train_logistic_ablation import fit, verify_model


def main():
    start = time.perf_counter()
    ab_path = OUTPUTS / "20261221_100515_logreg_ablation" / "run_summary.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    op, vp, ap, cp = [DATA / x for x in ("train.csv", "eval.csv", "train_review_audit.csv", "train_cleaned.csv")]
    assert sha(op) == ab["original_train_sha256"]
    assert sha(vp) == ab["validation_sha256"]
    assert sha(cp) == ab["cleaned_train_sha256"]
    assert sha(ap) == ab["audit_sha256"]
    assert sklearn.__version__ == ab["sklearn_version"]
    protected = {p: sha(p) for p in [op, vp, ap, cp, ab_path, *MODELS.rglob("*.joblib"), *MODELS.rglob("*.safetensors")]}
    orig, val = read_split("train"), read_split("eval")
    audit = pd.read_csv(ap, encoding="utf-8-sig", keep_default_na=False).set_index("group_id").loc[orig.group_id].reset_index(drop=True)
    assert len(orig) == 22845 and len(val) == 2975 and orig.group_id.is_unique
    assert not set(orig.group_id) & set(val.group_id)
    assert audit.original_label.tolist() == orig.label.tolist()
    removed = audit.action.eq("REMOVE").to_numpy()
    relabel = audit.action.eq("RELABEL").to_numpy()
    assert removed.sum() == 4574 and relabel.sum() == 585 and not (removed & relabel).any()
    revised = orig.copy()
    revised.loc[relabel, "label"] = audit.loc[relabel, "review_label"].astype(int).to_numpy()
    pd.testing.assert_frame_equal(revised.loc[~removed].reset_index(drop=True), read_split("train_cleaned").reset_index(drop=True), check_dtype=False)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_logreg_gradient_restore"
    out, md = OUTPUTS / run_id, MODELS / run_id
    out.mkdir(exist_ok=False)
    md.mkdir(exist_ok=False)
    paths = {"original_labels": (orig, "C_remove_only", "A_original"), "revised_labels": (revised, "D_both", "B_relabel_only")}
    seeds = [42, 43, 44]
    fractions = [0, 25, 50, 75, 100]
    rows, details = [], []

    def record(path, level, seed, frame, selection, result, reused=False):
        t = result["selected"]
        row = dict(path=path, restored_pct=level, seed=seed, restored_rows=int(selection.sum() - (~removed).sum()),
                   train_rows=len(frame), normal_rows=int((frame.label == 0).sum()), fraud_rows=int((frame.label == 1).sum()),
                   C=t["params"]["C"], threshold=t["threshold"], **t["validation"])
        rows.append(row)
        details.append(dict(**row, reused=reused, model=result,
                            restored_group_ids_sha256=hashlib.sha256("\n".join(orig.loc[selection & removed, "group_id"].astype(str)).encode()).hexdigest()))
        pd.DataFrame(rows).to_csv(out / "restoration_runs.csv", index=False, encoding="utf-8-sig")
        print(f"RESULT {path} {level}% seed={seed}: n={len(frame)}, F1={row['f1']:.6f}, recall={row['recall']:.6f}", flush=True)

    for path, (frame, low, high) in paths.items():
        for level, key, selection in [(0, low, ~removed), (100, high, np.ones(len(orig), dtype=bool))]:
            result = ab["results"][key]
            model = ROOT / result["model_path"]
            assert sha(model) == result["model_sha256"]
            verify_model(model, val, result["selected"]["validation"])
            record(path, level, "endpoint", frame.loc[selection], selection, result, True)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Same nested restored subset in both label paths. Class counts follow original removed labels.
        shuffles = [rng.permutation(np.flatnonzero(removed & (orig.label.to_numpy() == k))) for k in (0, 1)]
        previous = ~removed
        for level in fractions[1:-1]:
            selection = ~removed.copy()
            for pool in shuffles:
                selection[pool[:round(len(pool) * level / 100)]] = True
            assert (previous & ~selection).sum() == 0
            previous = selection
            for path, (frame, _, _) in paths.items():
                df = frame.loc[selection].copy()
                assert len(df) == selection.sum() and df.group_id.is_unique
                result = fit(f"{path}_{level}pct_seed{seed}", df, val, md)
                record(path, level, seed, df, selection, result)

    for p, h in protected.items():
        assert sha(p) == h, f"Existing artifact changed: {p}"
    assert len(rows) == 22
    for seed in seeds:
        for level in fractions[1:-1]:
            pair = [d for d in details if d["seed"] == seed and d["restored_pct"] == level]
            assert len(pair) == 2 and pair[0]["restored_group_ids_sha256"] == pair[1]["restored_group_ids_sha256"]
    metric_keys = list(details[0]["model"]["selected"]["validation"])
    aggregates = []
    for path in paths:
        for level in fractions:
            group = [r for r in rows if r["path"] == path and r["restored_pct"] == level]
            assert len(group) == (1 if level in (0, 100) else len(seeds))
            a = dict(path=path, restored_pct=level, repetitions=len(group), restored_rows=group[0]["restored_rows"], train_rows=group[0]["train_rows"])
            for k in metric_keys:
                v = np.array([r[k] for r in group], dtype=float)
                a[k+"_mean"] = float(v.mean())
                a[k+"_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
            aggregates.append(a)
    pd.DataFrame(aggregates).to_csv(out / "restoration_aggregates.csv", index=False, encoding="utf-8-sig")
    summary = dict(status="passed", run_id=run_id, validation_rows=len(val), seeds=seeds, fractions=fractions,
                   model_seed=SEED, sklearn_version=sklearn.__version__, original_train_sha256=sha(op),
                   validation_sha256=sha(vp), audit_sha256=sha(ap), cleaned_train_sha256=sha(cp),
                   vectorizer=ab["vectorizer"], selection_rule=ab["selection_rule"], threshold_rule=ab["threshold_rule"],
                   results=details, aggregates=aggregates, original_artifacts_preserved=True, test_set_used=False,
                   evaluation_limit="Validation-selected metrics only. Three nested stratified restoration orders, descriptive SD; endpoints reuse verified models. Restored uncertain rows use original labels; no causal claim of label correctness.",
                   elapsed_seconds=time.perf_counter()-start)
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(run_id=run_id, aggregates=aggregates, elapsed_seconds=summary["elapsed_seconds"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
