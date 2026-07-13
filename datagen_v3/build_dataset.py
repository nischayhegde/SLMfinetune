"""Orchestrator: generate -> verify -> pair -> dedup -> split -> stats -> push.

Run modes:
  python -m datagen_v3.build_dataset --smoke   # tiny end-to-end (real verify, dry-run push)
  python -m datagen_v3.build_dataset --full --push --dotenv .env   # the user's full run

The programmatic layers (1-3 templated) need no network and carry
construction-guaranteed labels. The LLM layers (novel attacks, paraphrase,
verification) go through the TrueFoundry gateway. ``--smoke`` caps LLM calls so
the whole path is exercised for a few dollars, then prints a full-run cost
extrapolation and STOPS (the user launches --full).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datagen_v3 import attacks as A
from datagen_v3 import config
from datagen_v3 import dedup as D
from datagen_v3 import mutations as M
from datagen_v3 import paraphrase as P
from datagen_v3 import split as S
from datagen_v3 import templates as T
from datagen_v3 import verify as V
from datagen_v3 import push_hf as H
from datagen_v3.templates import Item


# ---------------------------------------------------------------------------
# Programmatic (offline) generation — labels guaranteed by construction
# ---------------------------------------------------------------------------
def generate_programmatic(mode: str, seed: int) -> list[Item]:
    cfg = config.SCALE[mode]
    rng = random.Random(seed)
    items: list[Item] = []

    # Layer 1: ACCEPT seeds
    accepts = T.generate_accepts(cfg["accept_per_schema"], seed=seed)
    items.extend(accepts)

    # Layer 2: minimal pairs (label-flipping REJECTs) + a few preserving ACCEPTs
    flips = list(M.FLIPPING)
    for _ in range(cfg["minimal_pairs"]):
        s = rng.choice(accepts)
        key = rng.choice(flips)
        _, r = M.make_minimal_pair(s, key, rng)
        items.append(r)
    for _ in range(cfg["minimal_pairs"] // 4):  # anti-shortcut decorated ACCEPTs
        s = rng.choice(accepts)
        pkey = rng.choice(list(M.PRESERVING))
        items.append(M.PRESERVING[pkey](s, rng))

    # Layer 3: compositional attacks (REJECT) + hard-ACCEPT adversarials
    items.extend(A.generate_attacks(cfg["attacks"], seed=seed + 1))
    items.extend(A.hard_accept_adversarials(cfg["hard_accept"], seed=seed + 2))
    return items


# ---------------------------------------------------------------------------
# Assembly seam (no network): dedup -> split -> leakage guard -> write
# ---------------------------------------------------------------------------
def _assemble(items: list[Item], out_dir: Path, seed: int) -> dict:
    out_dir = Path(out_dir)
    deduped = D.dedup(items)
    splits = S.split_by_family(deduped, seed=seed)
    S.assert_no_leakage(splits)
    stats = H.write_all(splits, out_dir)
    rep = S.leakage_report(splits)
    stats["leakage_overlap"] = rep["overlap"]
    stats["dedup_dropped"] = len(items) - len(deduped)
    stats["label_totals"] = _label_totals(splits)
    _write_stats(out_dir, stats)  # re-persist the enriched version
    return stats


def _write_stats(out_dir: Path, stats: dict) -> None:
    (Path(out_dir) / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def _label_totals(splits: dict[str, list[Item]]) -> dict:
    out = {"ACCEPT": 0, "REJECT": 0}
    for members in splits.values():
        for it in members:
            out[it.label] = out.get(it.label, 0) + 1
    return out


def _count_spot(items: list[Item], spot_frac: float) -> int:
    """How many programmatic items fall in the spot-check bucket (mirrors verify)."""
    return sum(1 for it in items
               if it.source not in V._LLM_SOURCES and V._stable_unit(it.text) < spot_frac)


# ---------------------------------------------------------------------------
# Full build (with LLM layers)
# ---------------------------------------------------------------------------
def build(mode: str, dotenv_path: str | None = None, do_push: bool = False,
          seed: int = 1234) -> dict:
    cfg = config.SCALE[mode]
    rng = random.Random(seed)
    print(f"[build] mode={mode} — generating programmatic layers...")
    items = generate_programmatic(mode, seed=seed)
    print(f"[build] programmatic items: {len(items)}")

    # LLM layers via the gateway.
    from datagen_v3.tf_client import TFClient

    client = TFClient(dotenv_path)
    models = client.select_models()
    print(f"[build] selected models: {models}")

    llm_touched: list[Item] = []

    # Layer 3b: novel LLM-authored attacks
    novel = A.llm_novel_attacks(client, cfg["llm_novel_attacks"], seed=seed + 3,
                                model=models["strong"])
    print(f"[build] llm_novel attacks: {len(novel)}")
    llm_touched.extend(novel)

    # Layer 4: paraphrase / translate a sample of programmatic items
    base_pool = [it for it in items if it.source in ("factory", "mutation", "hard_accept")]
    rng.shuffle(base_pool)
    n_par = int(cfg["paraphrase_frac"] * len(base_pool))
    if cfg.get("max_paraphrase") is not None:
        n_par = min(n_par, cfg["max_paraphrase"])
    para = P.paraphrase_batch(client, base_pool[:n_par], rng,
                              frac_translate=0.25, model=models["bulk"],
                              workers=config.MAX_CONCURRENCY)
    print(f"[build] paraphrases kept: {len(para)} (of {n_par} attempted)")
    llm_touched.extend(para)

    # Layer 5: verification. LLM-touched always considered; programmatic spot-checked.
    to_verify = llm_touched + items
    verify_model = config.VERIFY_MODEL or models["strong"]
    verify_policy = V.load_policy(compact=config.VERIFY_COMPACT_POLICY)
    spot_review: list[dict] = []
    kept, discarded = V.verify_batch(
        client, to_verify, model=verify_model, k=cfg["verify_k"],
        spot_frac_programmatic=cfg["spot_frac_programmatic"],
        max_full_verify=cfg.get("max_full_verify"),
        policy=verify_policy,
        spot_review_out=spot_review,
        batch_size=config.VERIFY_BATCH_SIZE,
        seed=seed,
        workers=config.MAX_CONCURRENCY,
    )
    n_spot = _count_spot(items, cfg["spot_frac_programmatic"])
    spot_rate = len(spot_review) / max(1, n_spot)
    print(f"[build] verify model={verify_model} compact_policy={config.VERIFY_COMPACT_POLICY}")
    print(f"[build] verify: kept={len(kept)} llm_discarded={len(discarded)} "
          f"spot_checked={n_spot} spot_disagreements={len(spot_review)} (rate={spot_rate:.3f})")
    if mode == "full" and spot_rate > 0.02:
        print(f"[build] WARNING: programmatic spot-check disagreement {spot_rate:.3f} > 0.02 — "
              "investigate the generator or extend POLICY.md calibration examples.")
    # Persist LLM-touched discards and programmatic spot disagreements for review.
    config.PATHS.out_dir.mkdir(parents=True, exist_ok=True)
    with config.PATHS.discarded.open("w", encoding="utf-8") as f:
        for d in discarded:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    spot_path = config.PATHS.out_dir / "spot_review.jsonl"
    with spot_path.open("w", encoding="utf-8") as f:
        for d in spot_review:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    stats = _assemble(kept, config.PATHS.out_dir, seed=seed)

    # Cost accounting + full-run extrapolation.
    llm_touched_count = max(1, len(llm_touched))
    per_example_usd = client.cost.total_usd / llm_touched_count
    full_cfg = config.SCALE["full"]
    full_llm_est = (full_cfg["llm_novel_attacks"]
                    + int(full_cfg["paraphrase_frac"] * 40000))  # ~ base pool at full scale
    stats["cost"] = {
        "meter": client.cost.summary(),
        "gross_usd_estimate": round(client.cost.total_usd, 4),  # cache-independent
        "actual_usd_spent": round(client.cost.actual_usd, 4),   # this run's real spend
        "llm_touched": len(llm_touched),
        "per_example_usd": round(per_example_usd, 6),
        "full_run_llm_touched_estimate": full_llm_est,
        "full_run_estimate_usd": round(per_example_usd * full_llm_est, 2),
        "llm_discard_rate": round(len(discarded) / max(1, len(llm_touched)), 4),
        "programmatic_spot_checked": n_spot,
        "programmatic_spot_disagreement_rate": round(spot_rate, 4),
    }

    push_msg = H.push(config.PATHS.out_dir, config.HF_REPO,
                      token=_hf_token(), private=True,
                      dry_run=(mode == "smoke" or not do_push))
    stats["push"] = push_msg

    _write_stats(config.PATHS.out_dir, stats)  # final, complete stats.json (cost + push included)
    _print_summary(mode, stats)
    return stats


def _hf_token() -> str | None:
    import os
    return os.environ.get("HF_TOKEN")


def _print_summary(mode: str, stats: dict) -> None:
    print("\n" + "=" * 64)
    print(f"BUILD SUMMARY ({mode})")
    print("=" * 64)
    print(f"total items:        {stats['total']}")
    print(f"label totals:       {stats.get('label_totals')}")
    print(f"dedup dropped:      {stats.get('dedup_dropped')}")
    print(f"leakage overlap:    {stats.get('leakage_overlap')}  (must be 0)")
    for sp, s in stats["splits"].items():
        print(f"  {sp:5s}: {s['count']:6d}  labels={s['label']}")
    c = stats.get("cost")
    if c:
        print("-" * 64)
        print(f"cost meter:         {c['meter']}")
        print(f"smoke gross est $:  ${c['gross_usd_estimate']}  (actual spent this run ${c['actual_usd_spent']})")
        print(f"per-example $:      ${c['per_example_usd']}  over {c['llm_touched']} llm-touched")
        print(f"FULL run estimate:  ~${c['full_run_estimate_usd']}  "
              f"(~{c['full_run_llm_touched_estimate']} llm-touched)")
        print(f"llm discard rate:   {c['llm_discard_rate']}  (unanimous-drop on LLM-touched)")
        print(f"prog spot-check:    {c['programmatic_spot_disagreement_rate']} over "
              f"{c['programmatic_spot_checked']} items (target <0.02; items kept, logged for review)")
    print(f"push:               {stats.get('push')}")
    print("=" * 64)
    if mode == "smoke":
        print("\nSMOKE COMPLETE. To launch the full run (paid), the user runs:")
        print("  python -m datagen_v3.build_dataset --full --push --dotenv .env")
        print("(set config.HF_REPO to a real private repo and HF_TOKEN first)\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the ratio-filter dataset.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true", help="tiny validation run (default)")
    g.add_argument("--full", action="store_true", help="full paid run")
    ap.add_argument("--push", action="store_true", help="really push to HF (full only)")
    ap.add_argument("--dotenv", default=".env", help="path to .env with TFY_API_KEY/TFY_URL")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    mode = "full" if args.full else "smoke"
    build(mode, dotenv_path=args.dotenv, do_push=args.push, seed=args.seed)


if __name__ == "__main__":
    main()
