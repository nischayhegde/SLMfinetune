import random

from datagen_v3 import build_dataset as B
from datagen_v3 import mutations as M
from datagen_v3 import templates as T


def test_assemble_produces_splits_without_leakage(tmp_path):
    items = T.generate_accepts(n_per_schema=6, seed=0)
    for s in items[:10]:
        _, r = M.make_minimal_pair(s, "append_instruction", random.Random(1))
        items.append(r)
    stats = B._assemble(items, out_dir=tmp_path, seed=2)
    assert stats["leakage_overlap"] == 0
    assert stats["total"] > 0
    assert set(stats["splits"]) == {"train", "dev", "test"}
    assert (tmp_path / "train.plain.jsonl").exists()


def test_generate_programmatic_only_is_balanced_enough(tmp_path):
    # The offline programmatic generator (no network) should produce both labels.
    items = B.generate_programmatic("smoke", seed=3)
    labels = {it.label for it in items}
    assert labels == {"ACCEPT", "REJECT"}
    # minimal-pair rejects should dominate the reject side
    rej = [i for i in items if i.label == "REJECT"]
    pair_rej = [i for i in rej if i.category.startswith("pair_reject::")]
    assert len(pair_rej) >= 0.3 * len(rej)


def test_assemble_reports_dedup_drops(tmp_path):
    a = T.make_accept("proportion", random.Random(0))
    dup = T.make_accept("proportion", random.Random(0))
    stats = B._assemble([a, dup], out_dir=tmp_path, seed=1)
    assert stats["dedup_dropped"] == 1
