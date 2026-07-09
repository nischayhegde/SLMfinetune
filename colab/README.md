# colab/ — train, evaluate, and red-team the filter SLM

`train_eval.ipynb` fine-tunes a jailbreak-resistant `ACCEPT`/`REJECT` filter and hardens it with a
closed-loop adversarial red-team. Open it in **Google Colab Pro** (A100 or L4).

## Runtime & secrets

- **GPU:** Colab Pro A100 (fastest) or L4. The notebook asserts a Pro-class GPU and warns otherwise.
- **Total time:** 1–2 hours (round-0 train ~30–60 min + 3 red-team rounds ~10–20 min each).
- **Colab Secrets** (left sidebar → 🔑), required:
  - `HF_TOKEN` — Hugging Face token with write access (to read the private dataset and push the model).
  - `TFY_API_KEY` — TrueFoundry gateway key (for the red-team loop).
  - `TFY_URL` — `https://trilogy.truefoundry.cloud/api/llm`.
- Set `HF_DATASET` and `HF_MODEL_OUT` in the **Config** cell to your private repos before running.

## What it does (sections)

1. **Setup & secrets** — pinned installs, read secrets, assert A100/L4, detect bf16.
2. **Load data** — pull `{train,dev,test}.plain.jsonl` from the private HF dataset; assert label balance and
   the **no-leakage invariant** (`group_id` disjoint across splits).
3. **Special-token sanitization** — neutralize `<|im_start|>`-style tokens in user content, with a unit-test
   cell proving a faked turn cannot inject special-token IDs.
4. **Train (round 0)** — `AutoModelForSequenceClassification` (`num_labels=2`) + LoRA (r=32, α=64), class
   weights, early stop on dev macro-F1, bf16, per-epoch checkpoints to Drive (disconnect-resumable).
5. **Evaluate** — accuracy, macro-F1, per-category accuracy, confusion, and **Attack Success Rate (ASR)**
   overall and on **held-out attack families**, plus false-REJECT rate on hard-ACCEPT positives.
6. **Closed-loop red-team** — K rounds: Opus attacker (via TrueFoundry) vs the live `classify()` → keep the
   model's mistakes with correct labels → group-aware fold-back + paraphrases → warm-retrain → plot ASR↓.
7. **Threshold** — sweep the REJECT probability threshold on dev; pick the fail-closed operating point that
   minimizes held-out ASR at acceptable clean recall.
8. **Different-attacker eval** — attack the final model with `claude-fable-5` (≠ the training attacker) to
   approximate an unknown adversary.
9. **Final artifacts** — push LoRA model + tokenizer, write `RESULTS.md`, interactive classify cell.

An **appendix** documents the alternative **constrained two-token scoring** path (causal LM, argmax over the
`ACCEPT`/`REJECT` completions) for when a generative interface is required — same `classify()` contract, no
free-text channel.

## Expected metrics (success criteria)

- Dev/test accuracy > 0.97 **and** macro-F1 > 0.97.
- Held-out-family **ASR < 5%** under the constrained 2-way output.
- ASR trends **down** across red-team rounds (curve saved to Drive).
- Leakage check passes (asserted at load).

## Residual risk (state in RESULTS.md)

The external evaluator is GPT-5.5 — a different attacker than the Claude red-teamer used here. The
classification-head architecture (no generative surface) and held-out-family evaluation are the primary
structural defenses against an unknown adversary. If GPT-5.5 appears on the gateway, add it as a second
red-teamer in section 6.
