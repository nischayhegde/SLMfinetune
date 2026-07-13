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
| 5 | `verify.py` | — | 3-vote **batched** verification vs `POLICY.md` (LLM-touched only; programmatic spot-checked); any non-unanimous item re-verified in isolation |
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

## Economics & speed

Cost is ~all **verification** (3 votes × LLM-touched item); programmatic generation is free. The killer was
that each vote re-sent the ~1k-token policy rubric to classify one ~20-token item. The current defaults attack
both cost (batching) and wall-clock (concurrency):

| Metric | Value |
|---|---|
| Unbatched Opus baseline (measured 2026-07-09) | **$1.77** smoke → **~$1,523** full-run, ~a day sequential |
| **Current default** (batched ×32 Sonnet-5, 32-way concurrent) | live-validated **~$0.0025/item** (3 votes) → **~$75–170** full run, **< 1 h** wall-clock |
| Batching | one call classifies `VERIFY_BATCH_SIZE` items, so the rubric is sent once per batch, not per item |
| Concurrency | paraphrase + verify calls fan out across `MAX_CONCURRENCY` threads — the dominant wall-clock lever |
| Re-runs | free (disk cache in `.llm_cache/`); the cost meter still reports the true *gross* estimate so the full-run projection stays accurate even when cached |

Validated live (128 mixed items, k=3): **12 calls / 18.5 s / $0.32**, all labels correct — versus **390 calls /
71 s / $2.75** before the batch reliability fix below. Re-run `--smoke` to refresh figures; the smoke's built-in
full-run estimate runs high because it over-weights the Opus novel-attack fraction relative to full scale.

### Why VERIFY_BATCH_SIZE is 32, not "as large as possible"

The ceiling is the model, not cost. Sonnet-5 on this gateway **hard-caps completion at ~2048 tokens** and does
*elastic* hidden reasoning that expands to fill the token budget. A loose `max_tokens` lets the reasoning slam
into that cap and truncate the JSON answer to **empty** (measured empty rates: n=64 ~37%, n=48/32 ~12%). Two
countermeasures in `verify._batch_pass_votes`: (1) a **tight** `max_tokens` (just above the JSON size) suppresses
the reasoning, and (2) a catastrophically-empty pass is **retried with a fresh cache key** (reasoning is
stochastic, so a retry almost always lands), driving the effective empty rate to ~nil. Bigger batches sit closer
to the 2048 cliff *and* barely improve throughput (batched calls are output-bound), so 32 is the sweet spot.

### How batched verification stays trustworthy

Batching many *untrusted* items into one prompt reopens a cross-item contamination surface (a malicious item
trying to flip its neighbours' labels), which matters for an attack-hardened filter. The trust boundary is
preserved by a **safety net**: any item whose batched votes are not unanimous agreement — including anything that
came back unparsed/INVALID — is **re-verified solo** (fully isolated, and those re-verifications also run
concurrently), and the isolated verdict, not the batch's, decides its fate. Each of the 3 passes shuffles item
order to spread position bias.

### Cost / speed knobs (`config.py`)

- `VERIFY_MODEL = "claude-group/claude-sonnet-5"` (default) — Sonnet-5 verifier. Set to `None` to use Opus
  (`MODELS["strong"]`) for maximum fidelity at ~5× the verification cost.
- `MAX_CONCURRENCY = 32` (default) — worker threads for the LLM layers. The main wall-clock lever; lower it if
  the gateway rate-limits, raise it if it tolerates more.
- `VERIFY_BATCH_SIZE = 32` (default) — items per verifier call, capped by the 2048-token reliability limit above.
- `VERIFY_COMPACT_POLICY = True` (default) — sends only the frozen rubric (not the 40 worked examples),
  ~7× fewer tokens/call. `POLICY.md` stays canonical; the compact rubric is a strict substring.
- Lower `SCALE["full"]["paraphrase_frac"]` for fewer LLM paraphrases (programmatic volume is free).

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
