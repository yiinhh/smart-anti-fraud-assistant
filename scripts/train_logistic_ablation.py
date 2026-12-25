"""2x2 ablation of relabeling and removing uncertain rows; validation-only."""
import csv
import json
import time
from datetime import datetime
import joblib
import pandas as pd
import sklearn
from train_models import (ROOT, DATA, MODELS, OUTPUTS, SEED, VEC_ARGS,
                          TfidfVectorizer, read_split, scores, choose_threshold,
                          metrics, candidate_configs)
from train_logistic_cleaned import sha

def verify_model(path, df, expected):
    bundle = joblib.load(path)
    s = scores(bundle["classifier"], bundle["vectorizer"].transform(df.text), bundle["score_type"])
    m = metrics(df.label.to_numpy(), s, bundle["threshold"])
    assert all(abs(m[k]-v)<1e-10 for k,v in expected.items())
    return m

def fit(name, df, val, model_dir):
    t0 = time.perf_counter()
    vec = TfidfVectorizer(**VEC_ARGS)
    x = vec.fit_transform(df.text)
    xv = vec.transform(val.text)
    vec_seconds = time.perf_counter()-t0
    print(f"{name}: {x.shape}, vectorizing {vec_seconds:.2f}s", flush=True)
    trials, best = [], None
    for params, est, kind in candidate_configs()["logistic_regression"]:
        t = time.perf_counter()
        est.fit(x, df.label.to_numpy())
        fit_seconds = time.perf_counter()-t
        sc = scores(est, xv, kind)
        thr = choose_threshold(val.label.to_numpy(), sc)
        m = metrics(val.label.to_numpy(), sc, thr)
        trial = dict(params=params, score_type=kind, threshold=thr, fit_seconds=fit_seconds, validation=m)
        trials.append(trial)
        key = (m["f1"],m["recall"],m["pr_auc"])
        if best is None or key > best[0]:
            best = (key, trial, est)
        print(f"  C={params['C']} F1={m['f1']:.6f}, recall={m['recall']:.6f}, AP={m['pr_auc']:.6f}", flush=True)
    _, t, est = best
    path = model_dir / f"logistic_{name}.joblib"
    joblib.dump(dict(artifact_version=1, model_name="logistic_regression", vectorizer=vec,
                     classifier=est, threshold=t["threshold"], score_type=t["score_type"],
                     params=t["params"], sklearn_version=sklearn.__version__), path, compress=3)
    verify_model(path, val, t["validation"])
    return dict(selected=t, trials=trials, model_path=str(path.relative_to(ROOT)),
                model_sha256=sha(path), vectorizer_seconds=vec_seconds, feature_count=x.shape[1])

def main():
    start=time.perf_counter()
    bp=OUTPUTS/"model_metrics.json"
    cp=OUTPUTS/"20261221_100311_cleaned_logreg"/"run_summary.json"
    baseline=json.loads(bp.read_text(encoding="utf-8"))
    cleaned=json.loads(cp.read_text(encoding="utf-8"))
    original_model=MODELS/"logistic_regression.joblib"
    cleaned_model=ROOT/cleaned["model_path"]
    val_path=DATA/"eval.csv"
    orig_path=DATA/"train.csv"
    clean_path=DATA/"train_cleaned.csv"
    audit_path=DATA/"train_review_audit.csv"
    assert sha(orig_path)==baseline["dataset_sha256"]["train"]
    assert sha(val_path)==baseline["dataset_sha256"]["eval"]==cleaned["validation_sha256"]
    assert sha(clean_path)==cleaned["train_sha256"]
    assert sha(original_model)==cleaned["baseline_model_sha256"]
    assert sha(cleaned_model)==cleaned["artifact_sha256"]
    assert sklearn.__version__==baseline["sklearn_version"]==cleaned["sklearn_version"]
    protected={p:sha(p) for p in [bp,cp,val_path,orig_path,clean_path,audit_path,*MODELS.rglob("*.joblib"),*MODELS.rglob("*.safetensors")]}
    orig=read_split("train")
    val=read_split("eval")
    full=read_split("train_cleaned")
    audit=pd.read_csv(audit_path,encoding="utf-8-sig",keep_default_na=False)
    assert len(orig)==len(audit)==22845 and len(full)==18271 and len(val)==2975
    assert audit.group_id.is_unique and set(audit.group_id)==set(orig.group_id)
    assert not set(orig.group_id)&set(val.group_id)
    audit=audit.set_index("group_id").loc[orig.group_id].reset_index(drop=True)
    assert orig.label.tolist()==audit.original_label.tolist()
    assert audit.action.value_counts().to_dict()=={"KEEP":17686,"REMOVE":4574,"RELABEL":585}
    relabel=audit.action.eq("RELABEL").to_numpy()
    keep=~audit.action.eq("REMOVE").to_numpy()
    # B retains all rows, including uncertain rows with their original labels.
    B=orig.copy()
    B.loc[relabel,"label"]=audit.loc[relabel,"review_label"].astype(int).to_numpy()
    # C deletes the same rows as D but uses all remaining original labels.
    C=orig.loc[keep].copy()
    D=B.loc[keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(D,full.reset_index(drop=True),check_dtype=False)
    assert (B.label!=orig.label).sum()==585
    assert len(C)==len(full)
    run_id=datetime.now().strftime("%Y%m%d_%H%M%S")+"_logreg_ablation"
    out=OUTPUTS/run_id
    md=MODELS/run_id
    out.mkdir(exist_ok=False); md.mkdir(exist_ok=False)
    results={}
    A=baseline["final"]["logistic_regression"]
    verify_model(original_model,val,A["validation"])
    results["A_original"]=dict(selected=A,model_path=str(original_model.relative_to(ROOT)),model_sha256=sha(original_model),reused=True)
    results["B_relabel_only"]=fit("B_relabel_only",B,val,md)
    results["C_remove_only"]=fit("C_remove_only",C,val,md)
    d=cleaned["selected"]
    verify_model(cleaned_model,val,d["validation"])
    results["D_both"]=dict(selected=d,model_path=str(cleaned_model.relative_to(ROOT)),model_sha256=sha(cleaned_model),reused=True)
    rows=[]
    for (name,result), df in zip(results.items(),(orig,B,C,full)):
        t=result["selected"]
        rows.append(dict(group=name,train_rows=len(df),normal_rows=int((df.label==0).sum()),
                         fraud_rows=int((df.label==1).sum()),C=t["params"]["C"],
                         threshold=t["threshold"],**t["validation"]))
    for p,h in protected.items():
        assert sha(p)==h,f"Existing artifact changed: {p}"
    with (out/"validation_ablation.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    a,b,c,d=[r["f1"] for r in rows]
    effects=dict(relabel_without_removal=b-a, removal_without_relabel=c-a,
                 relabel_after_removal=d-c, removal_after_relabel=d-b,
                 interaction=d-b-c+a, both_vs_original=d-a)
    summary=dict(status="passed",run_id=run_id,validation_rows=len(val),validation_sha256=sha(val_path),
                 original_train_sha256=sha(orig_path),cleaned_train_sha256=sha(clean_path),audit_sha256=sha(audit_path),
                 seed=SEED,sklearn_version=sklearn.__version__,vectorizer=baseline["vectorizer"],
                 selection_rule=baseline["selection_rule"],threshold_rule=baseline["threshold_rule"],
                 comparison=rows,f1_effects=effects,results=results,original_artifacts_preserved=True,test_set_used=False,
                 evaluation_limit="Validation-selected scores; removal includes sample-count and sample-selection effects. No independent test estimate.",
                 elapsed_seconds=time.perf_counter()-start)
    (out/"run_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(run_id=run_id,comparison=rows,f1_effects=effects,elapsed_seconds=summary["elapsed_seconds"]),indent=2),flush=True)

if __name__=="__main__":
    main()
