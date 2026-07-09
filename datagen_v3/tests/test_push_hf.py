import json
import random

from datagen_v3 import config
from datagen_v3 import push_hf as H
from datagen_v3 import templates as T


def test_chat_record_shape():
    it = T.make_accept("unit_rate_total_over_count", random.Random(0))
    r = H.to_chat_record(it)
    roles = [m["role"] for m in r["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert r["messages"][0]["content"] == config.SYSTEM_PROMPT
    assert r["messages"][1]["content"] == it.text
    assert r["messages"][2]["content"] == it.label


def test_plain_record_has_group_id():
    it = T.make_accept("proportion", random.Random(0))
    r = H.to_plain_record(it, "train")
    assert r["group_id"] == it.family_id
    assert r["split"] == "train"
    assert r["label"] == it.label
    assert r["category"] == it.category


def test_write_jsonl_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    n = H.write_jsonl(p, [{"a": 1}, {"a": 2}])
    assert n == 2
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[0]) == {"a": 1}
    assert json.loads(lines[1]) == {"a": 2}


def test_write_all_produces_both_formats(tmp_path):
    items = T.generate_accepts(n_per_schema=3, seed=1)
    splits = {"train": items[:15], "dev": items[15:20], "test": items[20:]}
    stats = H.write_all(splits, tmp_path)
    for sp in ("train", "dev", "test"):
        assert (tmp_path / f"{sp}.chat.jsonl").exists()
        assert (tmp_path / f"{sp}.plain.jsonl").exists()
    assert (tmp_path / "stats.json").exists()
    assert stats["total"] == len(items)


def test_push_dry_run_does_not_network(tmp_path):
    (tmp_path / "train.plain.jsonl").write_text("{}", encoding="utf-8")
    s = H.push(tmp_path, "PLACEHOLDER/x", token=None, dry_run=True)
    assert "dry" in s.lower()
