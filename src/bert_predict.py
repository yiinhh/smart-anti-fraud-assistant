"""Offline BERT inference using the isolated training environment, if present."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from scripts.clean_data import clean_text

ROOT = Path(__file__).resolve().parents[1]
BERT_MODEL = ROOT / "models" / "bert" / "20261221_080426_full"
MAX_TOKENS = 256  # Match the formal training run.
WINDOW_STRIDE = 32


class BertInferenceError(RuntimeError):
    """A usable BERT model or inference environment is unavailable."""


def _python_executable() -> str:
    paths = [ROOT / ".venv" / "bert" / "Scripts" / "python.exe",
             ROOT / ".venv" / "bert" / "bin" / "python"]
    return str(next((p for p in paths if p.is_file()), Path(sys.executable)))


def _model_threshold() -> float:
    required = ("config.json", "model.safetensors", "tokenizer.json", "fraud_threshold.json")
    if any(not (BERT_MODEL / name).is_file() for name in required):
        raise BertInferenceError("正式 BERT 模型文件不完整，请从私有模型仓库复制完整模型目录。")
    # An LFS pointer is not a model weight file.
    if (BERT_MODEL / "model.safetensors").stat().st_size < 1_000_000:
        raise BertInferenceError("BERT 权重尚未下载，请在私有仓库运行 git lfs pull。")
    try:
        metadata = json.loads((BERT_MODEL / "fraud_threshold.json").read_text(encoding="utf-8"))
        threshold = float(metadata["threshold"])
        if metadata["positive_label"] != 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
    except (KeyError, ValueError, OSError) as exc:
        raise BertInferenceError("BERT 判定阈值文件无效。") from exc
    return threshold


def predict_bert_batch(chunks: list[str]) -> list[dict | None]:
    """Infer all document chunks in one worker, without writing input to disk."""
    threshold = _model_threshold()
    cleaned = [clean_text(chunk)[0] for chunk in chunks]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               PYTHONIOENCODING="utf-8")
    try:
        run = subprocess.run(
            [_python_executable(), "-m", "src.bert_predict"],
            input=json.dumps(cleaned, ensure_ascii=False), encoding="utf-8",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT, env=env,
            timeout=300, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        scores = json.loads(run.stdout)
        if not isinstance(scores, list) or len(scores) != len(chunks):
            raise ValueError("Invalid worker output")
    except subprocess.TimeoutExpired as exc:
        raise BertInferenceError("BERT 推理超时，请缩短文本或选择快速检测模式。") from exc
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        raise BertInferenceError("BERT 推理失败，请检查独立 BERT 环境和本地权重。") from exc

    results = []
    for chunk, score in zip(cleaned, scores):
        if score is None:
            results.append(None)
            continue
        score = float(score)
        if not 0 <= score <= 1:
            raise BertInferenceError("BERT 返回无效分数。")
        notice = "仅为模型风险提示，不能认定诈骗或保证安全；请通过官方渠道独立核实。"
        if len(chunk) <= 50:
            notice += " 当前文本较短，模型对此类样本的识别能力有限，请提供完整上下文。"
        results.append({
            "label": "suspected_fraud" if score >= threshold else "normal",
            "score": score, "threshold": threshold,
            "score_type": "uncalibrated_probability", "probability": None,
            "probability_threshold": None, "model_name": "bert", "evidence": [], "notice": notice,
        })
    return results


def _worker() -> None:
    # Heavy dependencies are loaded in the isolated process, not in Streamlit.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    chunks = json.load(sys.stdin)
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL, local_files_only=True)
    if model.config.label2id.get("suspected_fraud") != 1:
        raise ValueError("Unexpected BERT label mapping")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    windows, owners = [], []
    for i, chunk in enumerate(chunks):
        meaningful = re.sub(r"<(?:SPEAKER_\d+|EMAIL|URL|ID|PHONE|NUMBER)>", "", chunk)
        if not any(c.isalnum() for c in meaningful):
            continue
        encoded = tokenizer(chunk, truncation=True, max_length=MAX_TOKENS,
                            stride=WINDOW_STRIDE, return_overflowing_tokens=True)
        for j in range(len(encoded["input_ids"])):
            windows.append({k: encoded[k][j] for k in tokenizer.model_input_names if k in encoded})
            owners.append(i)
    scores: list[float | None] = [None] * len(chunks)
    with torch.inference_mode():
        for start in range(0, len(windows), 16):
            batch = tokenizer.pad(windows[start:start + 16], padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            values = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            for index, score in zip(owners[start:start + 16], values):
                scores[index] = score if scores[index] is None else max(scores[index], score)
    print(json.dumps(scores))


if __name__ == "__main__":
    _worker()
