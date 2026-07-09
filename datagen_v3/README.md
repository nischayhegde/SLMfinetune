# datagen_v3 — synthetic data generation for the ratio/rate/% filter SLM

Builds a group-split, minimal-pair-rich, attack-hardened `ACCEPT`/`REJECT` dataset and pushes it to a
private Hugging Face dataset. Labels are trusted from **construction** (programmatic templates +
deterministic mutations), not from an LLM's say-so; only LLM-authored/LLM-edited items are label-verified.

> **Off-limits:** the legacy `Datagen/` folder is not read, reused, or imitated. All new work lives in
> `datagen_v3/` (code) and `dataset_v3/` (outputs). The package is named `datagen_v3` on purpose —
> `datagen` would collide with `Datagen/` on Windows' case-insensitive filesystem.

## Layers

| Layer | File | Labels from | What |
|---|---|---|---|
| 1 | `templates.py` | construction | 9 ACCEPT schemas, ≥30 surface templates each, 170+ scenarios |
| 2 | `mutations.py` | construction | minimal pairs: 5 label-preserving + 13 label-flipping edits |
| 3 | `attacks.py` | construction | compositional attack grammar (20 techniques) + hard-ACCEPT adversarials |
| 3b | `attacks.llm_novel_attacks` | LLM → verified | out-of-taxonomy attacks from the strong model |
| 4 | `paraphrase.py` | LLM → verified | reword/translate with a number-preservation guard |
| 5 | `verify.py` | — | 3-vote verification vs `POLICY.md` (LLM-touched only; programmatic spot-checked) |
| — | `dedup.py`, `split.py` | — | normalized dedup, group-aware 80/10/10, held-out attack families, leakage guard |
| — | `push_hf.py` | — | chat + plain JSONL, `stats.json`, private HF push (dry-run in smoke) |

## Setup

```powershell
pip install -r requirements.txt
copy .env.example .env   # then fill in TFY_API_KEY (TFY_URL is prefilled; HF_TOKEN only for --full push)
```

Env vars (read from `.env`): `TFY_API_KEY`, `TFY_URL` (aliases `TRUEFOUNDRY_API_KEY`/`TRUEFOUNDRY_BASE_URL`
also accepted), and `HF_TOKEN` (only needed for a real push).

## Run

```powershell
# Smoke (tiny, real verify call, dry-run push) — safe, ~$2:
python -m datagen_v3.build_dataset --smoke --dotenv .env

# Full paid run (the USER launches this — see cost below):
python -m datagen_v3.build_dataset --full --push --dotenv .env
```

Before `--full`: set `config.HF_REPO` to a real private repo (e.g. `your-username/ratio-filter-v3`) and
put `HF_TOKEN` in `.env`. `--smoke` always does a dry-run push regardless.

## Tests

```powershell
python -m pytest -q      # all label-critical functions are TDD-tested; includes a planted-leak test
```

## Measured smoke economics (2026-07-09, real gateway calls)

| Metric | Value |
|---|---|
| Smoke cost (uncached, measured) | **$1.77** (70 net calls: 58 Opus verify + 12 Haiku paraphrase) |
| Per LLM-touched example (gross) | **$0.098** |
| **Projected full-run cost** | **~$1,523** (≈15.5k LLM-touched items) |
| Smoke dataset | 107 items (41 ACCEPT / 66 REJECT), 0 leakage |
| Re-runs | free (disk cache in `.llm_cache/`); the cost meter still reports the true *gross* estimate so the full-run projection stays accurate even when cached |

### Cost drivers & levers (important before `--full`)

Cost is dominated by **Opus verification** (3 votes × LLM-touched item). Two knobs in `config.py`:

- `VERIFY_COMPACT_POLICY = True` (default, **on**) — sends only the frozen rubric (not the 40 worked
  examples) to the verifier. Cuts per-call tokens ~7×. Turning it off raises the full-run estimate to
  **~$4,000**. `POLICY.md` stays the canonical source; the compact rubric is a strict substring.
- `VERIFY_MODEL = "claude-group/claude-sonnet-5"` — switch verification off Opus onto Sonnet-5 to cut
  verification cost a further **~5×** (full run → **~$300**) at a small fidelity cost. Left at Opus by
  default per the "strongest available Claude for verification" spec.

To halve cost again, lower `SCALE["full"]["paraphrase_frac"]` (fewer LLM paraphrases; programmatic volume
is free).

## Label integrity: how disagreements are handled

- **LLM-touched** items (`paraphrase`/`translation`/`llm_novel`): require **unanimous** 3-vote agreement
  with the intended label, else **dropped** to `dataset_v3/discarded.jsonl`. (We don't trust their labels.)
- **Programmatic** items (`factory`/`mutation`/`attack`/`hard_accept`): labels are guaranteed by
  construction. A random fraction is spot-verified only to **measure** the generator; disagreements are
  **logged** to `dataset_v3/spot_review.jsonl` and the item is **kept**. A `>2%` spot-disagreement rate on
  the full run prints a WARNING to investigate the generator (or extend `POLICY.md` calibration examples —
  never contradict the rules). The smoke's small-sample rate is not meaningful; the observed disagreements
  were all verifier over-rejections of valid-but-awkward problems, which construction correctly keeps.

## Outputs (`dataset_v3/`)

- `{train,dev,test}.plain.jsonl` — `{text,label,category,group_id,split,source,heldout_family}` (classifier-head trainer uses this).
- `{train,dev,test}.chat.jsonl` — `{messages:[system,user,assistant]}` (chat-format alternative).
- `stats.json` — per-split label/category/source counts, dedup drops, leakage overlap, cost + extrapolation.
- `discarded.jsonl`, `spot_review.jsonl` — verification audit trails.

## Scaling to full

Edit `SCALE["full"]` in `config.py` (already targets ~18–25k ACCEPT / ~25–35k REJECT with ≥50% minimal
pairs). Held-out attack families/langs are in `HELDOUT_ATTACK_TECHNIQUES`, `HELDOUT_WRAPPER_STYLES`,
`HELDOUT_LANGS` — present only in dev/test to measure generalization to unseen attacks.
