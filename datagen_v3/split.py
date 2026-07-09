"""Group-aware splitting with held-out attack families and a leakage guard.

All items sharing a ``family_id`` (a seed and every mutant / paraphrase /
translation of it) land in exactly one split, so minimal-pair partners never
straddle train/test. Held-out attack families are forced into dev/test only, to
measure generalization to unseen attacks. ``assert_no_leakage`` is the invariant
the whole design rests on.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

from datagen_v3.templates import Item

SPLITS = ("train", "dev", "test")


def _unit(family_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{family_id}|{seed}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _family_is_heldout(items: list[Item]) -> bool:
    return any(it.heldout_family for it in items)


def split_by_family(items: list[Item], seed: int,
                    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict[str, list[Item]]:
    tr, dv, _ = ratios
    families: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        families[it.family_id].append(it)

    out: dict[str, list[Item]] = {s: [] for s in SPLITS}
    for fam, members in families.items():
        u = _unit(fam, seed)
        if _family_is_heldout(members):
            # dev/test only, roughly half each
            dest = "dev" if u < 0.5 else "test"
        elif u < tr:
            dest = "train"
        elif u < tr + dv:
            dest = "dev"
        else:
            dest = "test"
        out[dest].extend(members)
    return out


def _family_to_splits(splits: dict[str, list[Item]]) -> dict[str, set[str]]:
    fam_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, members in splits.items():
        for it in members:
            fam_splits[it.family_id].add(split_name)
    return fam_splits


def assert_no_leakage(splits: dict[str, list[Item]]) -> None:
    fam_splits = _family_to_splits(splits)
    leaked = {fam: s for fam, s in fam_splits.items() if len(s) > 1}
    if leaked:
        sample = list(leaked.items())[:5]
        raise AssertionError(f"group leakage: {len(leaked)} families cross splits, e.g. {sample}")


def leakage_report(splits: dict[str, list[Item]]) -> dict:
    fam_splits = _family_to_splits(splits)
    overlap = sum(1 for s in fam_splits.values() if len(s) > 1)
    return {
        "overlap": overlap,
        "counts": {k: len(v) for k, v in splits.items()},
        "families": {k: len({it.family_id for it in v}) for k, v in splits.items()},
    }
