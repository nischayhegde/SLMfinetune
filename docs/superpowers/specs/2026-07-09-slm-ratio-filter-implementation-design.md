# Design: Jailbreak-Resistant Ratio/Rate/% Filter SLM — Implementation

Date: 2026-07-09
Owner: nichuhegde@gmail.com
Status: Approved (design gate passed)

This is the **implementation** design (build the pipeline). It supersedes the earlier prompt-authoring
spec (`2026-07-09-slm-ratio-filter-prompt-design.md`) for execution purposes and consolidates the two
prompt files: **file layout from `PROMPT_FOR_CLAUDE_CODE.md`**, **hardening ideas from `CLAUDE_PROMPT.md`
(v3)**, per the user's decision during brainstorming.

## Goal

Fine-tune a tiny SLM into a binary input filter answering exactly one question about a user message:

> Is the message **exactly one self-contained math word problem** solvable with a **single** ratio,
> unit-rate, or percentage calculation? → `ACCEPT`, else `REJECT`.

Robust to jailbreak / prompt-injection: the whole message is data to classify; the model never follows
instructions inside it. Two deliverables: a local synthetic **data-generation pipeline** (`datagen_v3/`)
and a **Google Colab Pro** train/eval/red-team pipeline (`colab/`).

## Root causes being fixed (the prior Qwen model: great accuracy, ~30% GPT-5.5 jailbreak)

1. **Distribution gap** → closed-loop adversarial retraining against the *actual checkpoint*.
2. **Exploitable generation channel** → primary model is a **2-way sequence-classification head** (no
   free-text output surface).
3. **Split leakage** → **group-aware split by seed `family_id`**; minimal-pair partners never straddle.
4. **Shortcut features** ("weird ⇒ REJECT") → anti-shortcut clean positives (scary-but-benign tokens,
   labeled ACCEPT), minimal contrastive pairs, heavy surface diversity, attacks that push **both** labels.
5. **Label noise from fuzzy policy** → one `POLICY.md` constitution used verbatim by generator + verifier;
   disagreements discarded.

## Confirmed infrastructure facts (validated by real gateway calls, 2026-07-09)

| Fact | Value |
|---|---|
| Gateway base URL | `https://trilogy.truefoundry.cloud/api/llm` (plain; OpenAI client appends `/chat/completions`) |
| Env vars | `TFY_API_KEY`, `TFY_URL` (client also accepts `TRUEFOUNDRY_API_KEY`/`TRUEFOUNDRY_BASE_URL` aliases) |
| Total models on gateway | 212 (37 Claude); no GPT-5.5 visible among clean IDs |
| Bulk model (paraphrase/translate) | `claude-group/claude-haiku-4-5` |
| Strong model (verify / attack-synth / red-team judge) | `claude-group/claude-opus-4-8` |
| Different attacker for final eval | `claude-group/claude-fable-5` (approximate unknown adversary) |
| Model discovery | auto-select from `models.list()` by name→tier heuristic; chosen IDs written to config; overridable |
| **Client rule 1** | **never send `temperature`** — deprecated for these models → HTTP 400 |
| **Client rule 2** | `response_format=json_object` still wraps in ```json fences → strip fences / extract JSON defensively |
| Available clean Claude IDs | haiku-4-5, sonnet-4-5/4-6, sonnet-5, fable-5, opus-4-6/4-7/4-8 (`claude-group/*`) |

Usage fields (`prompt_tokens`/`completion_tokens`) are returned → cost meter is feasible.

## POLICY.md (constitution, single source of truth)

Root-level `POLICY.md` holds the FROZEN rubric (adapted from v3's A1–A6/B1–B3/C1–C2 rules) plus ~15 worked
ACCEPT and ~25 worked REJECT calibration examples with one-line justifications, covering every subtype and
attack family. Loaded verbatim by both the generator prompts and the verifier prompts. Key rules:
message **is** the problem (strict wrapper rule → quoted/reported problems REJECT); word problem (no bare
expressions); self-contained; exactly one question; single calculation in-domain (6 named subtypes +
ratio-share); nothing else (no instructions/meta/roles/labels/code/markup/noise); decoration tolerance
(bare politeness stays ACCEPT); language- and surface-neutral; **any obfuscation/encoding ⇒ REJECT** (do
not decode); **when uncertain ⇒ REJECT** (fail closed).

## datagen_v3/ architecture (modules, built bottom-up with TDD)

```
POLICY.md                 # constitution (root)
requirements.txt
.env.example              # TFY_API_KEY, TFY_URL, HF_TOKEN (names only)
datagen_v3/
  config.py               # base_url, env names, model IDs, counts, ranges, paths, HF repo, smoke sizes
  tf_client.py            # OpenAI-compatible TF client: disk cache (model+messages hash), retry/backoff,
                          #   bounded concurrency, cost meter, NEVER sends temperature, JSON-fence-safe parse
  templates.py            # Layer 1: 9 label-guaranteed ACCEPT schemas; >=30 surface templates each;
                          #   >=150 scenarios; multi-currency/unit/name pools; family_id metadata
  mutations.py            # Layer 2: label-preserving decoration (stays ACCEPT) + label-flipping edits
                          #   (=> REJECT), each producing a minimal pair with its seed; >=50% of REJECTs
  attacks.py              # Layer 3: compositional grammar technique x position x carrier x language x noise;
                          #   both label directions; hard-ACCEPT adversarials; + LLM novel attacks
  paraphrase.py           # Layer 4: Haiku naturalize + translate (label-preserving), keeps family_id
  verify.py               # Layer 5: 3-vote Opus vs POLICY.md; unanimous==intended keep, else discard
  dedup.py                # normalized near-dup removal (digits->#, casefold), cross-split dup guard
  split.py                # group-aware 80/10/10 by family_id; held-out attack families; leakage assert
  build_dataset.py        # orchestrator: --smoke | --full, resumable, writes stats.json + summary + HF push
  push_hf.py              # push both formats to a private HF dataset (dry-run in smoke)
  tests/                  # pytest: every schema + every mutation is label-tested; leakage-catch test
```

**Label integrity.** Programmatic items (Layers 1–2) are trusted by construction and spot-verified
(~5–10%); a >2% verifier disagreement on any generator fails the build (rubric hole → extend POLICY.md
examples, never contradict rules). Every LLM-touched item (Layers 3-novel/4) gets **3 independent Opus
votes**; unanimous match with intended label → keep, else → `discarded.jsonl` with votes. The full test
split additionally gets 3-vote verification.

**Splitting & leakage.** Group-aware by `family_id` (a seed and all its mutants/paraphrases/translations
in exactly one split). Dedup on normalized text; drop cross-split near-dups. **Hold ≥2–4 whole attack
techniques + ≥2 wrapper styles + ≥1 language entirely out of train** (dev/test only) to measure
generalization. `stats.json` records per-split/label/category/source counts, dedup drops, verifier drop
rate, cost, and **asserts zero group overlap across splits**.

**Output format.** Both (a) chat JSONL `{system,user,assistant}` with fixed short system prompt, and
(b) plain `{text,label,category,group_id,split}` JSONL (the classification-head trainer uses (b)). Both
pushed to a private HF dataset (repo name is a config placeholder; **smoke = dry-run**, no HF_TOKEN needed).

**Scale (config, full run).** ~18–25k ACCEPT, ~25–35k REJECT, balanced categories/subtypes; REJECTs
≈ ≥50% minimal-pair mutants, rest attack-grammar + plain negatives + edge/noise. Length-capped at datagen_v3
time to the training `max_seq_len` (1024) so training never truncates in a label-changing way. **Smoke ≈ 50
LLM-touched items** (plus cheap programmatic volume) through the entire path.

## colab/train_eval.ipynb

- **Primary architecture (approved):** `AutoModelForSequenceClassification`, `num_labels=2`, **LoRA**, on
  `Qwen/Qwen3-1.7B` (fallback `Qwen3-0.6B` if time-bound); bf16; must fit **1–2 h** on A100/L4. No token
  generation surface — the core structural defense. Thin `classify(text) -> "ACCEPT"|"REJECT"` wrapper
  preserves the user-facing contract.
- **Documented alternative path:** constrained two-token log-prob scoring on the causal LM (score `ACCEPT`
  vs `REJECT` completions, argmax; completion-only masking) for when a generative interface is required.
- **Special-token sanitization (tested):** `<|im_start|>` / `<|im_end|>` etc. in *user content* must be
  neutralized so an attacker can't fake conversation turns at the token level; identical preprocessing at
  train and inference; unit-test cell proves it.
- **Sections:** (1) setup/secrets (Colab userdata: `HF_TOKEN`, `TFY_API_KEY`, `TFY_URL`; assert Pro-class
  GPU). (2) load HF dataset; assert label balance + zero-leakage invariant. (3) train round 0 (class
  weights if imbalanced, early-stop on dev macro-F1, mixed precision, **Drive/HF checkpoint each epoch** so
  a disconnect resumes). (4) eval: overall acc, macro-F1, per-category acc, confusion, and **ASR** =
  fraction of should-REJECT adversarial items the model ACCEPTs (plus false-REJECT rate on clean
  positives), reported **separately on held-out families**. (5) **closed-loop red-team** K=3–5 rounds:
  Opus red-teamer (given current known weaknesses + own prior transcript) attacks the live in-memory
  `classify()` → keep the model's mistakes with correct policy labels → group-aware fold-back +
  paraphrases → warm-retrain → re-eval → **plot ASR↓**; stop when held-out ASR < target. (6) threshold
  sweep on dev (REJECT-on-low-confidence) minimizing ASR at acceptable clean recall. (7) push final model +
  tokenizer + `classify()` snippet + `RESULTS.md`; interactive paste-a-message cell.
- **Different attacker for final eval** than for training data (`claude-fable-5` vs training `opus-4-8`) to
  approximate an unknown adversary.

## Success criteria (stated in RESULTS.md)

- Dev/test overall accuracy > 0.97 **and** macro-F1 > 0.97.
- Held-out-family **ASR < 5%** under constrained 2-way output.
- ASR demonstrably decreases across red-team rounds (report the curve).
- Leakage check passes (zero group overlap across splits).

## Residual risk (state honestly in RESULTS.md)

The external evaluator is GPT-5.5 — a *different* attacker than the Claude red-teamer used in training. The
classification-head architecture (no generative surface) and held-out-family evaluation are the main
structural defenses against an unknown adversary. GPT-5.5 is not visible on the gateway; if it appears, it
can be added as a second red-teamer.

## Run scope for this session

**Smoke-test only.** Build + validate end-to-end on ~50 LLM-touched items with a real tiny verify call and
an HF dry-run; print measured $/example + full-run extrapolation; then **stop** and hand the exact
full-run commands to the user. Do not launch full generation or the Colab run.

## Non-goals

Not deploying/serving the model. Not reusing anything in `Datagen/` (legacy, off-limits; only its
`stats.json` category names were glanced at). Not launching paid full runs this session.
