"""Local Chinese BERT sequence classification: smoke check or audited full training.

Does not load, tune on, or evaluate the test set. Never overwrites baseline models.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "bert_cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, average_precision_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed

DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
SEED = 42

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_labels(path):
    require(path.is_file(), f"Missing file: {path.name}")
    d = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype={"group_id":str,"source_row":str,"label":str})
    require({"text","label","group_id","source_row"} <= set(d.columns), f"Invalid columns: {path.name}")
    require(not d.empty and not d.group_id.duplicated().any() and not d.group_id.str.strip().eq("").any(), f"Empty or duplicate group: {path.name}")
    require(set(d.label)=={"0","1"} and not d.text.str.strip().eq("").any(), f"Invalid binary labels or text: {path.name}")
    return d

def audit_train():
    original = read_labels(DATA / "train.csv")
    cleaned = read_labels(DATA / "train_cleaned.csv")
    ap, sp = DATA / "train_review_audit.csv", DATA / "train_review_summary.json"
    require(ap.is_file() and sp.is_file(), "Full mode requires completed train_review_audit.csv and train_review_summary.json.")
    a = pd.read_csv(ap, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    require({"group_id","original_label","review_label","action"} <= set(a.columns), "Invalid audit schema.")
    require(len(a)==len(original) and not a.group_id.duplicated().any() and set(a.group_id)==set(original.group_id), "Audit must cover every original group exactly once.")
    a = a.set_index("group_id")
    o = original.set_index("group_id")
    c = cleaned.set_index("group_id")
    require(a.original_label.equals(o.loc[a.index,"label"].rename("original_label")), "Audit original labels do not match original training data.")
    actions = a.action.str.strip().str.upper()
    review = a.review_label.str.strip()
    require(actions.isin(["KEEP","RELABEL","REMOVE"]).all(), "Unknown action.")
    require(((actions=="REMOVE") == (review=="?")).all(), "REMOVE requires unclear label '?'; others must be binary.")
    remain = actions!="REMOVE"
    require(review[remain].isin(["0","1"]).all(), "Non-binary retained label.")
    require(((actions=="KEEP") == (remain & (review==a.original_label))).all(), "KEEP/RELABEL inconsistent with labels.")
    require(set(c.index)==set(a.index[remain]), "Cleaned groups do not match audit decisions.")
    require((c.label==review.loc[c.index]).all(), "Cleaned labels do not match audit.")
    require(list(cleaned.columns)==list(original.columns), "Cleaned train schema changed.")
    for col in original.columns:
        if col not in ("group_id","label"):
            require((c[col]==o.loc[c.index,col]).all(), f"Unlogged source/text change: {col}")
    summary = json.loads(sp.read_text(encoding="utf-8-sig"))
    require(isinstance(summary, dict), "Summary must be a JSON object.")
    print("Audit validated:", actions.value_counts().to_dict(), flush=True)
    return cleaned, DATA / "train_cleaned.csv", {k:sha(v) for k,v in {"audit":ap,"summary":sp}.items()}

class Encoded(Dataset):
    def __init__(self, frame, tokenizer, max_len):
        self.enc = tokenizer(frame.text.tolist(), truncation=True, max_length=max_len, padding=False)
        self.labels = frame.label.astype(int).tolist()
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {**{k:v[i] for k,v in self.enc.items()},"labels":self.labels[i]}

def calc(y, s, threshold):
    p = (s>=threshold).astype(int)
    tn,fp,fn,tp = map(int, confusion_matrix(y,p,labels=[0,1]).ravel())
    return dict(accuracy=float(accuracy_score(y,p)),precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),f1=float(f1_score(y,p,zero_division=0)),pr_auc=float(average_precision_score(y,s)),tn=tn,fp=fp,fn=fn,tp=tp)

def threshold_on_validation(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(t),where=(p[:-1]+r[:-1])>0)
    i=max(range(len(t)),key=lambda i:(float(f[i]),float(r[i]),-float(t[i])))
    return float(t[i])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["smoke","full"],required=True)
    parser.add_argument("--model",default="google-bert/bert-base-chinese")
    parser.add_argument("--max-length",type=int,default=256)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--grad-accum",type=int,default=4)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--lr",type=float,default=2e-5)
    parser.add_argument("--smoke-train",type=int,default=128)
    parser.add_argument("--smoke-eval",type=int,default=64)
    args=parser.parse_args()
    require(args.max_length in range(16,513) and args.batch_size>0 and args.grad_accum>0 and args.epochs>0,"Invalid hyperparameters.")
    require(torch.cuda.is_available(), "CUDA unavailable. Stop; no silent CPU fallback.")
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda")
    cap=torch.cuda.get_device_capability()
    name=torch.cuda.get_device_name()
    print(f"CUDA {torch.version.cuda}; {name}; capability {cap}; {torch.cuda.get_device_properties(0).total_memory/2**30:.2f} GiB",flush=True)
    set_seed(SEED)
    original_meta=json.loads((OUT/"model_metrics.json").read_text(encoding="utf-8"))
    val_path=DATA/"eval.csv"
    require(sha(val_path)==original_meta["dataset_sha256"]["eval"],"Validation set changed; stop.")
    val=read_labels(val_path)
    if args.mode=="smoke":
        train_path=DATA/"train.csv"
        train=read_labels(train_path)
        require(sha(train_path)==original_meta["dataset_sha256"]["train"],"Original train changed; stop.")
        train,_=train_test_split(train,train_size=args.smoke_train,stratify=train.label,random_state=SEED)
        val,_=train_test_split(val,train_size=args.smoke_eval,stratify=val.label,random_state=SEED)
        epochs=1
        audit_hash={}
    else:
        train,train_path,audit_hash=audit_train()
        epochs=args.epochs
    require(not(set(train.group_id)&set(val.group_id)),"Group overlap with validation.")
    # Use official frozen source files, no dataset text goes to the model hub.
    run_id=datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.mode
    out=OUT/"bert"/run_id
    model_dir=MODELS/"bert"/run_id
    out.mkdir(parents=True,exist_ok=False); model_dir.mkdir(parents=True,exist_ok=False)
    # Pin the verified upstream checkpoint; full runs use the verified local cache.
    load_opts={"trust_remote_code":False,"local_files_only":args.mode=="full"}
    if args.model=="google-bert/bert-base-chinese":
        load_opts["revision"]="8f23c25b06e129b6c986331a13d8d025a92cf0ea"
    tokenizer=AutoTokenizer.from_pretrained(args.model,**load_opts)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,num_labels=2,id2label={0:"normal",1:"suspected_fraud"},label2id={"normal":0,"suspected_fraud":1},**load_opts).to(device)
    collate=DataCollatorWithPadding(tokenizer,padding=True,pad_to_multiple_of=8,return_tensors="pt")
    train_d=Encoded(train,tokenizer,args.max_length)
    val_d=Encoded(val,tokenizer,args.max_length)
    train_dl=DataLoader(train_d,batch_size=args.batch_size,shuffle=True,collate_fn=collate,num_workers=0,pin_memory=True,generator=torch.Generator().manual_seed(SEED))
    val_dl=DataLoader(val_d,batch_size=args.batch_size,shuffle=False,collate_fn=collate,num_workers=0,pin_memory=True)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16)
    steps=math.ceil(len(train_dl)/args.grad_accum)*epochs
    optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    schedule=get_linear_schedule_with_warmup(optim,num_warmup_steps=max(0,int(steps*.1)),num_training_steps=steps)
    print(f"{args.mode}: train={len(train)} val={len(val)} epochs={epochs}, steps={steps}, dtype={dtype}, max_length={args.max_length}",flush=True)
    best=None; history=[]; total=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,epochs+1):
        started=time.perf_counter();model.train();optim.zero_grad(set_to_none=True); losses=[]; updates=0
        for i,batch in enumerate(train_dl):
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            group_n=min(args.grad_accum,len(train_dl)-(i//args.grad_accum)*args.grad_accum)
            with torch.autocast(device_type="cuda",dtype=dtype):
                loss=model(**batch).loss
            require(bool(torch.isfinite(loss).item()),"Non-finite training loss.")
            losses.append(float(loss.detach().item()))
            scaler.scale(loss/group_n).backward()
            if (i+1)%args.grad_accum==0 or i+1==len(train_dl):
                scaler.unscale_(optim); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old_scale=scaler.get_scale(); scaler.step(optim); scaler.update()
                if scaler.get_scale()>=old_scale:
                    schedule.step(); updates+=1
                optim.zero_grad(set_to_none=True)
            if (i+1)%100==0 or (i+1)==len(train_dl):
                print(f"epoch {epoch} step {i+1}/{len(train_dl)} loss={np.mean(losses[-100:]):.4f}",flush=True)
        require(updates>0,"No optimizer update occurred.")
        torch.cuda.synchronize()
        train_sec=time.perf_counter()-started
        model.eval(); ys=[]; ss=[]
        with torch.no_grad():
            for batch in val_dl:
                y=batch.pop("labels").numpy()
                with torch.autocast(device_type="cuda",dtype=dtype):
                    logits=model(**{k:v.to(device,non_blocking=True) for k,v in batch.items()}).logits
                score=torch.softmax(logits.float(),dim=-1)[:,1].cpu().numpy()
                ys.extend(y.tolist());ss.extend(score.tolist())
        y=np.asarray(ys);s=np.asarray(ss);require(np.isfinite(s).all(),"Non-finite validation predictions.")
        t=threshold_on_validation(y,s); met=calc(y,s,t)
        item={"epoch":epoch,"train_loss":float(np.mean(losses)),"optimizer_updates":updates,"train_seconds":train_sec,"train_examples_per_second":len(train)/train_sec,"threshold":t,"metrics":met}
        history.append(item);print(json.dumps(item,ensure_ascii=False),flush=True)
        key=(met["f1"],met["recall"],met["pr_auc"])
        if best is None or key>best[0]:
            best=(key,item)
            model.save_pretrained(model_dir,safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
            (model_dir/"fraud_threshold.json").write_text(json.dumps({"threshold":t,"score_type":"uncalibrated_probability","positive_label":1,"selected_epoch":epoch},indent=2),encoding="utf-8")
    require(best is not None,"No model checkpoint selected.")
    # Load the saved checkpoint onto CPU and verify finite, correctly shaped output.
    reloaded=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True).eval()
    example=tokenizer("请核实订单信息。",return_tensors="pt",max_length=args.max_length,truncation=True)
    with torch.no_grad():
        pred=reloaded(**example).logits
        require(tuple(pred.shape)==(1,2) and torch.isfinite(pred).all().item(),"Saved model reload failed.")
    summary={"status":"passed","mode":args.mode,"run_id":run_id,"model_id":args.model,"resolved_revision":getattr(model.config,"_commit_hash",None),"model_path":str(model_dir.relative_to(ROOT)),"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":name,"mixed_precision":str(dtype),"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"train_rows":len(train),"eval_rows":len(val),"train_sha256":sha(train_path),"validation_sha256":sha(val_path),"audit_sha256":audit_hash,"max_length":args.max_length,"batch_size":args.batch_size,"gradient_accumulation":args.grad_accum,"epochs":epochs,"elapsed_seconds":time.perf_counter()-total,"history":history,"best_validation":best[1],"test_set_used":False}
    (out/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print("PASS: training, finite validation, saved weights reloaded.",flush=True)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
