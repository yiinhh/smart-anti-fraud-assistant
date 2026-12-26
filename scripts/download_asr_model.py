"""Download a local faster-whisper model for offline speech recognition.

The app does not send audio to a remote service. Run this script once on a
machine with network access, then keep the downloaded directory under models/.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "small"
MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
}
DEFAULT_ENDPOINT = "https://hf-mirror.com"


def main() -> int:
    parser = argparse.ArgumentParser(description="下载本地语音识别模型")
    parser.add_argument("--model", choices=MODEL_REPOS, default=DEFAULT_MODEL,
                        help="模型规模（默认 small；中文建议 small）")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT,
                        help="Hugging Face 下载端点，默认使用 hf-mirror.com")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="模型保存目录")
    args = parser.parse_args()

    # xet can bypass mirrors; use the regular HTTP download path for predictable
    # behavior on networks where only the mirror is reachable.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少 huggingface_hub，请先安装 requirements.txt 中的依赖。", file=sys.stderr)
        return 1

    repo_id = MODEL_REPOS[args.model]
    target = args.output_dir or (ROOT / "models" / "asr" / f"faster-whisper-{args.model}")
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    print(f"下载 {repo_id} 到 {target}")
    print(f"端点：{args.endpoint}")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            endpoint=args.endpoint,
            max_workers=4,
        )
    except Exception as exc:
        print(f"下载失败：{exc}", file=sys.stderr)
        print("可以检查网络，或用 --endpoint 指定可访问的 Hugging Face 镜像。", file=sys.stderr)
        return 1

    files = [path for path in target.rglob("*") if path.is_file()]
    size_mb = sum(path.stat().st_size for path in files) / (1024 * 1024)
    print(f"完成：{len(files)} 个文件，{size_mb:.1f} MB")
    print(f"模型目录：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
