"""Matched-size, matched-class-count random-removal control for the ablation."""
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
    start=time.perf_counter()
    base_path=OUTPUTS/"model_metrics.json"
    ab_path=OUTPUTS/"20261221_100515_logreg_ablation"/"run_summary.json"
    baseline=json.loads(base_path.read_text(encoding="utf-8"))
    ab=json.loads(ab_path.read_text(encoding="utf-8"))
    op,vp,ap=DATA/"train.csv",DATA/"eval.csv",DATA/"train_review_audit.csv"
    assert sha(op)==ab["original_train_sha256"]==baseline["dataset_sha256"]["train"]
    assert sha(vp)==ab["validation_sha256"]==baseline["dataset_sha256"]["eval"]
    assert sha(ap)==ab["audit_sha256"]
    assert sklearn.__version__==ab["sklearn_version"]
    protected={p:sha(p) for p in [op,vp,ap,base_path,ab_path,*MODELS.rglob("*.joblib"),*MODELS.rglob("*.safetensors")]}
    orig,val=read_split("train"),read_split("eval")
    assert len(orig)==22845 and len(val)==2975
    assert not set(orig.group_id)&set(val.group_id)
    a,c=ab["comparison"][0],ab["comparison"][2]
    counts=[c["normal_rows"],c["fraud_rows"]]
    audit=pd.read_csv(ap,encoding="utf-8-sig",keep_default_na=False).set_index("group_id")
    assert audit.index.is_unique and set(audit.index)==set(orig.group_id)
    assert audit.loc[orig.group_id,"original_label"].tolist()==orig.label.tolist()
    targeted=orig.loc[audit.loc[orig.group_id,"action"].ne("REMOVE").to_numpy()]
    assert [int((targeted.label==k).sum()) for k in (0,1)]==counts==[9058,9213]
    for name in ("A_original","C_remove_only"):
        x=ab["results"][name]
        path=ROOT/x["model_path"]
        assert sha(path)==x["model_sha256"]
        verify_model(path,val,x["selected"]["validation"])
    seeds=[42,43,44,45,46]
    run_id=datetime.now().strftime("%Y%m%d_%H%M%S")+"_logreg_random_removal"
    out=OUTPUTS/run_id; md=MODELS/run_id
    out.mkdir(exist_ok=False); md.mkdir(exist_ok=False)
    runs=[]; rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(orig.label.to_numpy()==k),size=counts[k],replace=False) for k in (0,1)]))
        df=orig.iloc[ix].copy()
        assert len(df)==18271 and df.group_id.is_unique
        assert [int((df.label==k).sum()) for k in (0,1)]==counts
        # Order of training rows is retained; original labels never changed.
        ids=df.group_id.astype(str).to_list()
        h=hashlib.sha256("\n".join(ids).encode()).hexdigest()
        r=fit(f"random_seed_{seed}",df,val,md)
        r.update(sample_seed=seed,selected_group_ids_sha256=h,
                 targeted_removed_rows_retained=int((audit.loc[df.group_id,"action"]=="REMOVE").sum()))
        runs.append(r)
        t=r["selected"]
        rows.append(dict(sample_seed=seed,train_rows=len(df),normal_rows=counts[0],fraud_rows=counts[1],
                         C=t["params"]["C"],threshold=t["threshold"],**t["validation"]))
    assert len({r["selected_group_ids_sha256"] for r in runs})==len(seeds)
    for p,h in protected.items():
        assert sha(p)==h,f"Existing artifact changed: {p}"
    with (out/"random_removal_runs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metric_keys=list(runs[0]["selected"]["validation"])
    aggregates={}
    for k in metric_keys:
        v=np.array([r[k] for r in rows],dtype=float)
        aggregates[k]=dict(mean=float(v.mean()),sample_std=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()),
                           mean_minus_original=float(v.mean()-a[k]),mean_minus_targeted=float(v.mean()-c[k]))
    summary=dict(status="passed",run_id=run_id,repetitions=len(seeds),sampling_seeds=seeds,
                 train_rows=18271,normal_rows=counts[0],fraud_rows=counts[1],validation_rows=len(val),
                 original_train_sha256=sha(op),validation_sha256=sha(vp),audit_sha256=sha(ap),
                 model_seed=SEED,sklearn_version=sklearn.__version__,vectorizer=baseline["vectorizer"],
                 selection_rule=baseline["selection_rule"],threshold_rule=baseline["threshold_rule"],
                 controls=[a,c],runs=runs,comparison=rows,aggregates=aggregates,
                 original_artifacts_preserved=True,test_set_used=False,
                 evaluation_limit="Matched counts and original labels; results are validation-selected, not independent testing. Repeated subsets overlap; descriptive sample SD, not an independent confidence interval.",
                 elapsed_seconds=time.perf_counter()-start)
    (out/"run_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(run_id=run_id,comparison=rows,aggregates=aggregates,elapsed_seconds=summary["elapsed_seconds"]),indent=2),flush=True)
if __name__=="__main__":
    main()
