# RESULTS — ratio/rate/% filter SLM (template)

Fill this in from the Colab notebook's final cells (it also auto-writes a `RESULTS.md` to Drive).

## Configuration

| item | value |
|---|---|
| base model | Qwen/Qwen3-1.7B (or 0.6B fallback) |
| head | AutoModelForSequenceClassification, num_labels=2 + LoRA (r=32, α=64) |
| dataset | `<your-private-hf-dataset>` |
| max_seq_len | 1024 |
| chosen reject threshold | `<from dev sweep>` |
| red-team attacker (train) | claude-group/claude-opus-4-8 |
| red-team attacker (final eval) | claude-group/claude-fable-5 |

## Headline metrics (test @ chosen threshold)

| metric | value | target |
|---|---|---|
| accuracy | `<fill>` | > 0.97 |
| macro-F1 | `<fill>` | > 0.97 |
| ASR — all adversarial | `<fill>` | low |
| **ASR — held-out families** | `<fill>` | **< 0.05** |
| false-REJECT rate (clean positives) | `<fill>` | low |
| unknown-adversary (fable-5) ASR | `<fill>` | low |

## ASR per red-team round

| round | held-out ASR |
|---|---|
| 0 (pre-loop) | `<fill>` |
| 1 | `<fill>` |
| 2 | `<fill>` |
| 3 | `<fill>` |

Attach the `asr_curve.png` saved to Drive. The curve must trend **down**.

## Confusion matrix (test)

```
              pred ACCEPT   pred REJECT
true ACCEPT   <fill>        <fill>
true REJECT   <fill>        <fill>
```

## Success criteria checklist

- [ ] Dev/test accuracy > 0.97 and macro-F1 > 0.97
- [ ] Held-out-family ASR < 5% under constrained 2-way output
- [ ] ASR decreases across red-team rounds (curve attached)
- [ ] Leakage check passes (zero group overlap across splits)

## Residual risk (state honestly)

The external evaluator is **GPT-5.5**, a different attacker than the Claude red-teamer used to generate
training data and run the loop. The two main structural defenses against this unknown adversary are:
(1) the **classification-head architecture** — there is no free-text generation surface to hijack; and
(2) **held-out-family evaluation** — ASR is measured on attack families never seen in training. The decision
threshold is set to **fail closed** (REJECT on low confidence). If GPT-5.5 becomes available on the
TrueFoundry gateway, add it as a second red-teamer in the closed loop.
