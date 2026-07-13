# Jailbreak-Resistant "single ratio/rate/% word problem" filter SLM

Builds a tiny binary classifier that answers exactly one question about a user message:

> **Is the message EXACTLY ONE self-contained math word problem solvable with a SINGLE ratio, unit-rate,
> or percentage calculation?** → `ACCEPT`, else `REJECT`.

The whole user message is data to classify; the model never follows instructions inside it. This rebuild
targets the known root causes of the prior model's ~30% jailbreak rate: distribution gap (closed-loop
adversarial retraining), exploitable generation channel (classification head, no free-text surface), split
leakage (group-aware splits), shortcut features (minimal pairs + anti-shortcut positives), and label noise
(one `POLICY.md` constitution used by generator and verifier).

## Live demo and models

- **Live browser demo:** [nishegde/ratio-filter-demo](https://huggingface.co/spaces/nishegde/ratio-filter-demo)
- **LoRA adapter:** [nishegde/ratio-filter-qwen3-1.7b-lora](https://huggingface.co/nishegde/ratio-filter-qwen3-1.7b-lora)
- **4-bit ONNX/WebGPU model:** [nishegde/ratio-filter-qwen3-1.7b-onnx](https://huggingface.co/nishegde/ratio-filter-qwen3-1.7b-onnx)

The free Static Space runs inference in the visitor's browser, so prompt text stays local. It requires a
recent desktop Chrome/Edge with WebGPU and a one-time approximately 1.08 GB model download.

## Layout

| Path | What |
|---|---|
| `POLICY.md` | The frozen ACCEPT/REJECT constitution — single source of truth for generator + verifier. |
| `datagen_v3/` | Synthetic data-generation pipeline (TrueFoundry Claude gateway → private HF dataset). See `datagen_v3/README.md`. |
| `colab/train_eval.ipynb` | Colab Pro train / eval / closed-loop red-team notebook. See `colab/README.md`. |
| `local/` | Local training, inference, Gradio UI, and adversarial-evaluation tools. |
| `final_lora/` | Published PEFT adapter and tokenizer. |
| `hf_space/` | Source for the browser-only Hugging Face Static Space. |
| `docs/superpowers/specs/` | Design spec. `docs/RESULTS_TEMPLATE.md` — results template. |
| `requirements.txt`, `.env.example` | Deps and secret names (fill `.env`; only `.env.example` is committed). |
| `Datagen/` | **Legacy, off-limits.** Not read, reused, or imitated. |

## Quick start

```powershell
pip install -r requirements.txt
copy .env.example .env          # fill TFY_API_KEY (TFY_URL prefilled; HF_TOKEN only for --full push)
python -m pytest -q             # 99 tests, all green (labels are TDD-tested; includes a planted-leak test)
python -m datagen_v3.build_dataset --smoke --dotenv .env   # tiny end-to-end (~$2), dry-run push
```

## Status & handoff (smoke-complete)

Everything is built and validated on a tiny batch through the real gateway. **The two paid/long runs are
yours to launch** — they are one command each:

1. **Full data generation** (~$1,523 est., dominated by Opus verification — see cost levers in
   `datagen_v3/README.md`):
   ```powershell
   # first: set config.HF_REPO to a real private repo, and put HF_TOKEN in .env
   python -m datagen_v3.build_dataset --full --push --dotenv .env
   ```
2. **Colab training + red-team**: open `colab/train_eval.ipynb` in Colab Pro (A100/L4), set `HF_DATASET`
   and `HF_MODEL_OUT`, add `HF_TOKEN`/`TFY_API_KEY`/`TFY_URL` to Colab Secrets, and run all cells
   (1–2 hours).

### Measured smoke results (real gateway, 2026-07-09)

- 107-item dataset (41 ACCEPT / 66 REJECT), **0 group leakage** (asserted), both chat + plain JSONL formats.
- Verification: LLM-touched items unanimous-verified (2 dropped); programmatic items trusted by
  construction, spot-checks logged not dropped.
- Cost: **$1.77 actual**, **$0.098 / LLM-touched example**, **~$1,523 full-run estimate**.

### Success criteria (verified in Colab, stated in RESULTS.md)

Dev/test accuracy > 0.97 and macro-F1 > 0.97; held-out-family ASR < 5%; ASR decreases across red-team
rounds; leakage check passes.

### Residual risk

The external evaluator is GPT-5.5 — a different attacker than the Claude red-teamer used here. The
classification-head architecture (no generative surface) and held-out-family evaluation are the primary
structural defenses against an unknown adversary; the decision threshold fails closed (REJECT on low
confidence).
