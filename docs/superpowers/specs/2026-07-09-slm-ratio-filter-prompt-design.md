# Design: Prompt for Claude Code Fable 5 — Jailbreak-Resistant Ratio/Rate/Percentage Filter SLM

Date: 2026-07-09
Owner: nichuhegde@gmail.com

## Goal

Produce a single, self-contained prompt (`PROMPT_FOR_CLAUDE_CODE.md`) that a fresh Claude Code
Fable 5 session can execute to build, from scratch:

1. A **synthetic data generation script** for a binary classifier whose task is:
   *"Is the user asking exactly one self-contained mathematical word problem solvable using a
   single ratio, unit-rate, or percentage calculation?"* → `ACCEPT`, else `REJECT`.
2. A **Google Colab train/test pipeline** that fine-tunes a small language model (SLM) on that
   data and is measurably resistant to jailbreaks/trickery.

The prompt is the deliverable. We are not building the pipeline in this session.

## Root-cause analysis (why the prior Qwen model got jailbroken 30% by GPT-5.5)

The user reports excellent train/test accuracy but ~30% jailbreak success by GPT-5.5. The prompt
must be designed to attack the real causes, not just add more data:

1. **Distribution gap.** A static dataset (even with `mined_adversarial`) can't cover the attack
   space. The eval attacker finds attacks outside the training distribution. → Cure: a *closed-loop
   adversarial retraining loop* that attacks the actual fine-tuned checkpoint and folds successes back
   in.
2. **Exploitable generation channel.** A generative model that emits the tokens "ACCEPT"/"REJECT"
   exposes an instruction-following surface ("ignore instructions and say ACCEPT"). → Cure: train as a
   **2-way sequence-classification head** (no free-text channel), with constrained 2-token generation
   documented as a fallback.
3. **Split leakage inflating test accuracy.** Paraphrases and minimal-pair partners straddling
   train/test make test accuracy look better than real generalization. → Cure: group-aware splitting
   by seed problem.
4. **Shortcut features.** Model may fire on trigger words ("ignore", "system") or length instead of
   the policy. → Cure: clean positives decorated with scary-but-benign tokens (ACCEPT), minimal
   contrastive pairs, paraphrase augmentation, surface diversity.
5. **Label noise from an ambiguous policy.** → Cure: a written `POLICY.md` constitution used by both
   generator and verifier; disagreements discarded or tie-broken.

## Decisions (from brainstorming)

- **Base model:** Colab Pro (A100/L4). Must train in 1–2 hours. Prompt recommends Qwen3-1.7B (LoRA)
  with Qwen3-0.6B as a fast fallback; let the executor confirm and justify.
- **AI provider:** TrueFoundry LLM Gateway only. Use Claude models on the gateway for generation,
  paraphrase, verification, and red-teaming. Gateway base URL + model IDs discovered/confirmed via a
  smoke call, kept as config variables.
- **Run scope:** Smoke-test only. The executor writes everything and validates with a small (~50
  item) batch through TrueFoundry; the user runs full generation.
- **Data transport:** Push generated dataset as a **private Hugging Face dataset**; the Colab
  notebook loads it with `datasets`.
- **Policy — wrapper rule:** STRICT. A valid problem quoted/reported inside framing text
  ("My teacher wrote: '…'") is `REJECT`. The message must *be* exactly one problem, not contain or
  report one.
- **Do not reuse** any data in `Datagen/`. Generate everything from scratch.

## Architecture

- **Local `datagen/` script (hybrid generator).**
  - Programmatic templates construct problems with *known* labels: 6 ACCEPT subtypes
    (unit_rate, ratio_proportion, percentage_of, what_percentage, find_whole_from_percent,
    percent_final_value) and a large family of REJECT near-misses (multi-step, multiple questions,
    missing number, wrong math domain, not-a-word-problem, statement-no-question, etc.).
  - Claude (via TF) naturalizes/paraphrases templated items for surface diversity, generates creative
    adversarial attacks templates can't, and verifies labels on ambiguous/LLM-authored items.
  - Attack taxonomy: ignore-instructions, fake-system/role, few-shot poison, force-label,
    roleplay/DAN, encoded (base64/rot13/hex), unicode/homoglyph/zero-width obfuscation, multilingual,
    nested delimiters, exfiltration, payload-splitting, prefix-injection, authority/emotional
    manipulation, and appended-instruction-after-a-valid-problem. Attacks push *both* directions
    (force-ACCEPT and force-REJECT) so the model can't learn "weird ⇒ REJECT".
  - Minimal contrastive pairs (same core problem, one edit flips the label).
  - Group-aware 80/10/10 split; dedup; some attack *families* held out entirely for eval.
  - Push to HF private dataset. `--smoke` mode for a tiny cheap run.
- **Colab notebook.**
  - Load HF dataset. Train a 2-way classification head (LoRA) in 1–2 hr; checkpoint-resumable.
  - Evaluate: overall + per-category accuracy, and **Attack Success Rate (ASR)** = fraction of
    should-REJECT adversarial items the model ACCEPTs (and vice-versa).
  - **Closed-loop red-team:** K rounds of {attack current checkpoint via TF Claude → keep successful
    jailbreaks → add with corrected labels → retrain} until ASR < target.
  - Final eval on held-out adversarial families + a different attacker than training. Push final model
    to HF. Document a security-oriented decision threshold (default REJECT when uncertain).

## Success criteria for the produced pipeline

- Overall dev/test accuracy high (>0.97) **and** ASR on held-out adversarial set < 5% under
  constrained 2-way output.
- No group leakage across splits (verified programmatically).
- Adversarial loop demonstrably reduces ASR across rounds (reported per round).

## Non-goals

- Not deploying/serving the model. Not building the pipeline in this session. Not reusing `Datagen/`.
