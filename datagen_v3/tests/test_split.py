import random

import pytest

from datagen_v3 import attacks as A
from datagen_v3 import config
from datagen_v3 import dedup as D
from datagen_v3 import split as S
from datagen_v3 import templates as T


def test_normalize_collapses_digits_and_case():
    a = D.normalize("A car goes 300 mi!")
    b = D.normalize("a  car   goes 999 mi")
    assert a == b


def test_dedup_removes_normalized_dups():
    a = T.make_accept("proportion", random.Random(0))
    b = T.make_accept("proportion", random.Random(0))  # identical seed => identical text
    out = D.dedup([a, b])
    assert len(out) == 1


def test_dedup_keeps_distinct():
    items = T.generate_accepts(n_per_schema=5, seed=1)
    out = D.dedup(items)
    assert len(out) == len(items)


def test_split_keeps_families_together():
    items = T.generate_accepts(n_per_schema=20, seed=1)
    splits = S.split_by_family(items, seed=2)
    S.assert_no_leakage(splits)
    assert set(splits) == {"train", "dev", "test"}


def test_all_items_land_somewhere():
    items = T.generate_accepts(n_per_schema=10, seed=7)
    splits = S.split_by_family(items, seed=2)
    total = sum(len(v) for v in splits.values())
    assert total == len(items)


def test_planted_leak_is_caught():
    items = T.generate_accepts(n_per_schema=5, seed=3)
    splits = S.split_by_family(items, seed=4)
    victim = splits["train"][0]
    splits["test"].append(victim)  # same family_id now in two splits
    with pytest.raises(AssertionError):
        S.assert_no_leakage(splits)


def test_heldout_families_never_in_train():
    tech = config.HELDOUT_ATTACK_TECHNIQUES[0]
    atk = [A.compose_attack(tech, "suffix", "no_problem", "en", "clean", random.Random(i))
           for i in range(20)]
    splits = S.split_by_family(atk, seed=5)
    assert all(not it.heldout_family for it in splits["train"])
    # they should all be present in dev/test
    assert len(splits["dev"]) + len(splits["test"]) == len(atk)


def test_leakage_report_zero_overlap():
    items = T.generate_accepts(n_per_schema=8, seed=9)
    splits = S.split_by_family(items, seed=3)
    rep = S.leakage_report(splits)
    assert rep["overlap"] == 0
