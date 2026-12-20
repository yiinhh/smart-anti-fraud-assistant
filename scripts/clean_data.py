"""Deterministic, local-only cleaning of the three pinned anti-fraud source files."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
MANIFEST = ROOT / "docs" / "data-manifest.json"
PRIORITY = {"train": 0, "eval": 1, "test": 2}
THRESHOLD_NUM, THRESHOLD_DEN = 9, 10
MIN_NEAR_CHARS = 20
SPEAKER = re.compile(r"(^|\s)([\u4e00-\u9fff]{2,4})\s*[:：]")
MASKS = [
    ("email", re.compile(r"[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
    ("url", re.compile(r"(?:https?://|www\.)[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*", re.I), "<URL>"),
    ("id", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "<ID>"),
    ("phone", re.compile(r"(?<!\d)(?:(?:\+?86)[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"), "<PHONE>"),
    ("long_number", re.compile(r"(?<!\d)\d(?:[ -]?\d){11,18}(?!\d)"), "<NUMBER>"),
]


@dataclass(frozen=True)
class Record:
    text: str
    label: int
    source_split: str
    row: int


def clean_text(text: str) -> tuple[str, Counter]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if not unicodedata.category(c).startswith("C") or c in "\n\r\t")
    hits = Counter()
    speakers = {}

    def speaker(match):
        name = match.group(2)
        if name not in speakers:
            speakers[name] = len(speakers) + 1
        hits["speaker"] += 1
        return match.group(1) + f"<SPEAKER_{speakers[name]}>:"

    text = SPEAKER.sub(speaker, text)
    for name, pattern, replacement in MASKS:
        text, count = pattern.subn(replacement, text)
        if count:
            hits[name] += count
    return re.sub(r"\s+", " ", text).strip(), hits


def canonical(text):
    """The model receives readable text; this compact key is only for duplicate checks."""
    return re.sub(r"\s+", "", text).casefold()


def parse_record(item, split, row):
    if not isinstance(item, dict):
        return None, Counter()
    text = item.get("input")
    output = item.get("output")
    try:
        label = (json.loads(output) if isinstance(output, str) else output)["is_fraud"]
    except (TypeError, KeyError, ValueError):
        return None, Counter()
    if not isinstance(text, str) or not text.strip() or type(label) is not bool:
        return None, Counter()
    cleaned, hits = clean_text(text)
    # A string made only of punctuation, whitespace, or redaction markers has no usable content.
    meaningful = re.sub(r"<(?:SPEAKER_\d+|EMAIL|URL|ID|PHONE|NUMBER)>", "", cleaned)
    if not any(c.isalnum() for c in meaningful):
        return None, hits
    return Record(cleaned, int(label), split, row), hits


def preferred(group):
    return min(group, key=lambda r: (-PRIORITY[r.source_split], r.row))


def exact_deduplicate(records):
    groups = defaultdict(list)
    for r in records:
        groups[canonical(r.text)].append(r)
    kept, removed = [], Counter()
    for group in groups.values():
        if len({r.label for r in group}) > 1:
            removed["exact_conflict_groups"] += 1
            removed["exact_conflict_rows"] += len(group)
        else:
            kept.append(preferred(group))
            removed["exact_duplicate_rows"] += len(group) - 1
    return kept, removed


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def near_deduplicate(records):
    """Exact prefix filtering of set Jaccard >= .90 on character trigrams.

    The candidate prefix is ordered by corpus frequency (rarest first), then
    integer token id. The length/prefix filters are safe for this Jaccard
    definition; short strings are left to exact deduplication.
    """
    vocab = {}
    frequency = Counter()
    sets = []
    for r in records:
        key = canonical(r.text)
        if len(key) < MIN_NEAR_CHARS:
            sets.append(set())
            continue
        tokens = {key[i:i+3] for i in range(len(key) - 2)}
        ids = {vocab.setdefault(tok, len(vocab)) for tok in tokens}
        sets.append(ids)
        frequency.update(ids)

    index = defaultdict(list)
    uf = UnionFind(len(records))
    pair_count = 0
    cross_split_pairs = 0
    for i in sorted(range(len(sets)), key=lambda j: (len(sets[j]), j)):
        a = sets[i]
        n = len(a)
        if not n:
            continue
        prefix_len = n - math.ceil(THRESHOLD_NUM * n / THRESHOLD_DEN) + 1
        prefix = sorted(a, key=lambda tok: (frequency[tok], tok))[:prefix_len]
        candidates = set()
        for tok in prefix:
            candidates.update(index[tok])
        for j in candidates:
            b = sets[j]
            if len(b) * THRESHOLD_DEN < n * THRESHOLD_NUM:
                continue
            overlap = len(a & b)
            if overlap * THRESHOLD_DEN >= THRESHOLD_NUM * (n + len(b) - overlap):
                uf.union(i, j)
                pair_count += 1
                cross_split_pairs += records[i].source_split != records[j].source_split
        for tok in prefix:
            index[tok].append(i)

    grouped = defaultdict(list)
    for i, r in enumerate(records):
        grouped[uf.find(i)].append(r)
    kept, counts = [], Counter(near_pairs=pair_count, near_cross_split_pairs=cross_split_pairs)
    for group in grouped.values():
        if len({r.label for r in group}) > 1:
            counts["near_conflict_groups"] += 1
            counts["near_conflict_rows"] += len(group)
        else:
            kept.append(preferred(group))
            counts["near_duplicate_rows"] += len(group) - 1
    return kept, counts


def counts_by_split(records):
    result = {s: {"rows": 0, "normal": 0, "fraud": 0} for s in PRIORITY}
    for r in records:
        result[r.source_split]["rows"] += 1
        result[r.source_split]["fraud" if r.label else "normal"] += 1
    return result


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=["text", "label", "source", "source_split", "source_row", "group_id"])
        out.writeheader()
        for r in sorted(records, key=lambda v: v.row):
            out.writerow({"text": r.text, "label": r.label, "source": "quanshiyun/anti_fraud_dataset",
                          "source_split": r.source_split, "source_row": r.row,
                          "group_id": hashlib.sha256(canonical(r.text).encode()).hexdigest()})


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records, masks, input_counts, invalid = [], Counter(), Counter(), Counter()
    for entry in manifest["files"]:
        split, path = entry["split"], RAW / entry["name"]
        if not path.is_file():
            raise SystemExit(f"Missing data: {path.name}; see data/README.md")
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Source file mismatch: {path.name}; clean the pinned version only.")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        input_counts[split] = len(data)
        for row, item in enumerate(data, 1):
            record, hits = parse_record(item, split, row)
            masks.update(hits)
            if record is None:
                invalid[split] += 1
            else:
                records.append(record)
    before = counts_by_split(records)
    exact, exact_stats = exact_deduplicate(records)
    print(f"Valid after cleaning: {len(records)}; after exact dedup: {len(exact)}", flush=True)
    kept, near_stats = near_deduplicate(exact)
    after = counts_by_split(kept)
    print(f"After near dedup: {len(kept)}", flush=True)
    removal = {k: exact_stats[k] for k in ("exact_duplicate_rows", "exact_conflict_groups", "exact_conflict_rows")}
    removal.update({k: near_stats[k] for k in ("near_pairs", "near_cross_split_pairs", "near_duplicate_rows", "near_conflict_groups", "near_conflict_rows")})
    accounting = sum(input_counts.values()) - sum(invalid.values()) - sum(removal[k] for k in ("exact_duplicate_rows", "exact_conflict_rows", "near_duplicate_rows", "near_conflict_rows"))
    assert accounting == len(kept)
    assert len({canonical(r.text) for r in kept}) == len(kept)
    for split in PRIORITY:
        assert after[split]["normal"] and after[split]["fraud"], f"{split} lost a class"

    OUT.mkdir(parents=True, exist_ok=True)
    for split in PRIORITY:
        write_csv(OUT / f"{split}.csv", [r for r in kept if r.source_split == split])
    stats = {"source": "quanshiyun/anti_fraud_dataset", "raw_rows": dict(input_counts),
             "invalid_rows": {s: invalid[s] for s in PRIORITY}, "valid_before_dedup": before,
             "redaction_matches": dict(masks), "deduplication": removal, "final": after,
             "total_final_rows": len(kept), "exact_cross_split_overlap": 0,
             "near_method": "canonical character trigram set Jaccard >= 0.90, minimum 20 characters; connected components; test > eval > train",
             "limitations": "Pattern masking is not guaranteed anonymization; near duplicate metric does not detect all semantic paraphrases."}
    (OUT / "cleaning_report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

