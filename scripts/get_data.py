"""Download/verify the three pinned source files; never print or publish raw text."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen, Request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "data-manifest.json"
DEST = ROOT / "data" / "raw"


def sha256(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def verify(path, entry):
    return (path.is_file() and path.stat().st_size == entry["bytes"]
            and sha256(path) == entry["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Download from the original source after reviewing license and privacy considerations.")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        target = DEST / entry["name"]
        if target.exists():
            if not verify(target, entry):
                raise SystemExit(f"Checksum mismatch: {target.name}; existing file unchanged.")
        elif args.download:
            url = manifest["source"] + "/resolve/main/" + entry["name"]
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=DEST, suffix=".part", delete=False) as fh:
                    tmp = Path(fh.name)
                    with urlopen(Request(url, headers={"User-Agent": "course-project-data-fetch/1.0"}), timeout=90) as response:
                        shutil.copyfileobj(response, fh)
                if not verify(tmp, entry):
                    raise SystemExit(f"Source changed or download incomplete: {entry['name']}; check upstream version.")
                if target.exists():
                    raise SystemExit(f"File appeared during download: {target.name}; not overwritten.")
                tmp.rename(target)
            finally:
                if tmp is not None and tmp.exists():
                    tmp.unlink()
        else:
            raise SystemExit(f"Missing {target.name}. Review data/README.md, then download or copy the source file.")
        print(f"OK {target.name} ({entry['bytes']} bytes, SHA-256 verified)")
    print("All three source files verified. Do not commit data/raw/.")


if __name__ == "__main__":
    main()
