"""Tests use fabricated neutral strings; never load raw dialogue into test output."""
from pathlib import Path
import importlib.util
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "clean_data.py"
spec = importlib.util.spec_from_file_location("clean_data", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_masking_and_normalization():
    text, hits = mod.clean_text("张小明：  联系 test@example.invalid 或 13800000000")
    assert "张小明" not in text and "13800000000" not in text
    assert "<SPEAKER_1>" in text and "<EMAIL>" in text and "<PHONE>" in text
    assert hits["speaker"] == hits["email"] == hits["phone"] == 1


def test_exact_duplicate_split_priority_and_conflicts():
    records = [mod.Record("普通 文本", 0, "train", 1), mod.Record("普通文本", 0, "test", 2),
               mod.Record("标签冲突", 0, "eval", 3), mod.Record("标签冲突", 1, "train", 4)]
    kept, counts = mod.exact_deduplicate(records)
    assert kept == [records[1]]
    assert counts["exact_duplicate_rows"] == 1 and counts["exact_conflict_rows"] == 2


def test_high_similarity_pair_keeps_test():
    base = "这是为了验证文本近重复检测功能而创建的一段普通测试文本，包含足够多的不同字符。"
    a = mod.Record(base, 0, "train", 1)
    b = mod.Record(base + "啊", 0, "test", 1)
    c = mod.Record("一小段无关的短句", 0, "eval", 1)
    kept, counts = mod.near_deduplicate([a,b,c])
    assert b in kept and a not in kept and c in kept
    assert counts["near_cross_split_pairs"] == 1


def test_strict_bool_label_and_empty_text():
    assert mod.parse_record({"input":"正常交流","output":'{"is_fraud":"false"}'}, "train", 1)[0] is None
    assert mod.parse_record({"input":"  ","output":'{"is_fraud":false}'}, "train", 2)[0] is None


def test_near_conflicts_removed():
    base = "这是另一条为了验证冲突处理而创建的普通文本，其中包含足够多的字符。"
    kept, counts = mod.near_deduplicate([mod.Record(base, 0, "train", 1),
                                         mod.Record(base+"啊", 1, "test", 1)])
    assert not kept and counts["near_conflict_rows"] == 2
