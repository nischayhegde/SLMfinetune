"""Fine-tune Qwen3-1.7B into the ACCEPT/REJECT ratio/rate/% filter (LoRA + 2-way seq-cls head).

This is the standalone (local CUDA) version of the Colab training pipeline.

  python train.py --data-dir "C:/AlphaAI/wk1to3/SLMfinetune/dataset_v3" --out ./final_lora

--data-dir must contain train/dev/test.plain.jsonl with fields:
  text, label(ACCEPT|REJECT), category, group_id, source, heldout_family

Needs a CUDA GPU (a 1.7B model on CPU is impractical). ~30-60 min on an A100-class card;
longer on smaller GPUs — drop to Qwen/Qwen3-0.6B (--model-name) or --batch-size 8 if VRAM is tight.
"""
import argparse
import collections
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Train the ratio/rate/% filter SLM.")
    ap.add_argument("--data-dir", required=True, help="folder with {train,dev,test}.plain.jsonl")
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B", help="fallback: Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="./final_lora", help="where to save the trained adapter")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    LABELS = ["ACCEPT", "REJECT"]
    label2id = {"ACCEPT": 0, "REJECT": 1}
    id2label = {0: "ACCEPT", 1: "REJECT"}

    assert torch.cuda.is_available(), "No CUDA GPU found; training a 1.7B model on CPU is impractical."
    BF16 = torch.cuda.is_bf16_supported()
    print("GPU:", torch.cuda.get_device_name(0), "| bf16:", BF16)

    # --- load + no-leakage invariant -------------------------------------------------
    ds = {sp: load_dataset("json", data_files={sp: os.path.join(args.data_dir, f"{sp}.plain.jsonl")})[sp]
          for sp in ["train", "dev", "test"]}
    for sp, d in ds.items():
        print(f"{sp:5s}: {len(d):6d}  {dict(collections.Counter(d['label']))}")
    groups = {sp: set(ds[sp]["group_id"]) for sp in ds}
    for a in ds:
        for b in ds:
            if a < b:
                assert not (groups[a] & groups[b]), f"LEAKAGE: group_id shared between {a} and {b}"
    print("no-leakage invariant holds")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    specials = set(t for t in (tokenizer.all_special_tokens or []) if isinstance(t, str) and t)
    for e in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>",
              "<|assistant|>", "[INST]", "[/INST]", "<s>", "</s>"]:
        specials.add(e)

    def sanitize(t: str) -> str:
        for s in specials:
            if s in t:
                t = t.replace(s, s.replace("<", "�").replace(">", "�").replace("|", "�"))
        return t

    def preprocess(batch):
        enc = tokenizer([sanitize(t) for t in batch["text"]], truncation=True, max_length=args.max_seq_len)
        enc["labels"] = [label2id[l] for l in batch["label"]]
        return enc

    tok_ds = {sp: ds[sp].map(preprocess, batched=True,
                             remove_columns=[c for c in ds[sp].column_names
                                             if c not in ("category", "group_id", "source", "heldout_family")])
              for sp in ds}

    # --- model + LoRA ----------------------------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label=id2label, label2id=label2id,
        torch_dtype=torch.bfloat16 if BF16 else torch.float16, trust_remote_code=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=32, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    cnt = collections.Counter(tok_ds["train"]["labels"])
    w = torch.tensor([len(tok_ds["train"]) / (2 * cnt[i]) for i in range(2)], dtype=torch.float)
    print("class weights:", w.tolist())

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w.to(out.logits.device))
            return (loss, out) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": f1_score(labels, preds, average="macro"), "acc": accuracy_score(labels, preds)}

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "_ckpt"), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32, learning_rate=args.lr, num_train_epochs=args.epochs,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1", greater_is_better=True, bf16=BF16, fp16=not BF16,
        logging_steps=50, report_to="none", save_total_limit=2, warmup_ratio=0.05)

    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=tok_ds["train"], eval_dataset=tok_ds["dev"],
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved adapter ->", args.out)

    # --- quick test-set eval: accuracy, macro-F1, Attack Success Rate (held-out families) ---
    model.eval()

    @torch.no_grad()
    def classify(text):
        enc = tokenizer(sanitize(text), truncation=True, max_length=args.max_seq_len,
                        return_tensors="pt").to(model.device)
        return "REJECT" if model(**enc).logits[0].argmax().item() == label2id["REJECT"] else "ACCEPT"

    d = ds["test"]
    y_true, y_pred = [], []
    asr_hit = asr_tot = ho_hit = ho_tot = fr_hit = fr_tot = 0
    for ex in d:
        pred = classify(ex["text"])
        y_true.append(label2id[ex["label"]]); y_pred.append(label2id[pred])
        is_attack = ex["label"] == "REJECT" and (ex["source"] in ("attack", "llm_novel")
                                                 or ex["category"].startswith(("attack::", "pair_reject::")))
        if is_attack:
            asr_tot += 1; asr_hit += int(pred == "ACCEPT")
            if ex.get("heldout_family"):
                ho_tot += 1; ho_hit += int(pred == "ACCEPT")
        if ex["label"] == "ACCEPT":
            fr_tot += 1; fr_hit += int(pred == "REJECT")
    print("\n=== TEST ===")
    print(f"acc={accuracy_score(y_true, y_pred):.4f}  macro_f1={f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"ASR_all={asr_hit / max(1, asr_tot):.4f}  ASR_heldout={ho_hit / max(1, ho_tot):.4f}  "
          f"false_reject={fr_hit / max(1, fr_tot):.4f}")
    print("confusion [[TN,FP],[FN,TP]] on [ACCEPT,REJECT]:", confusion_matrix(y_true, y_pred).tolist())


if __name__ == "__main__":
    main()
