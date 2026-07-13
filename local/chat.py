"""Interactive REPL to "chat" with the ratio/rate/% filter SLM (CUDA).

The SLM is a CLASSIFIER, not a generative chatbot: you type a message and it replies
ACCEPT or REJECT (with a confidence). Handy for probing its jailbreak resistance by hand
— try injections, wrappers, weird-but-valid problems, etc.

  python chat.py --model ./final_lora

In-chat commands:
  /help              show commands
  /threshold <0..1>  change the REJECT cutoff (higher = more fail-closed)
  /quit  (or Ctrl-D) exit
"""
import argparse

from slm_common import load_filter


def _bar(p, width=24):
    """ASCII confidence bar for p_reject (left=ACCEPT side, right=REJECT side)."""
    n = int(round(p * width))
    return "[" + "-" * (width - n) + "#" * n + "]"


def main():
    ap = argparse.ArgumentParser(description="Interactive classifier REPL for the filter SLM.")
    ap.add_argument("--model", required=True, help="path to the unzipped LoRA adapter folder (final_lora)")
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--threshold", type=float, default=0.5, help="REJECT if p_reject >= threshold")
    args = ap.parse_args()

    print("loading model (first run downloads the base model, ~3.4 GB) ...")
    classify, model, tokenizer, _ = load_filter(args.model, base_model=args.base)
    device = next(model.parameters()).device
    thr = args.threshold

    print("=" * 60)
    print("  ratio/rate/% filter SLM — interactive classifier")
    print(f"  device: {device}   threshold: {thr:.2f}")
    print("  type a message -> ACCEPT / REJECT.  /help for commands, /quit to exit.")
    print("=" * 60)

    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not text:
            continue

        if text.startswith("/"):
            cmd, *rest = text.split(maxsplit=1)
            if cmd in ("/quit", "/exit", "/q"):
                print("bye")
                break
            if cmd == "/help":
                print("  /threshold <0..1>  set REJECT cutoff (now %.2f)\n"
                      "  /quit              exit" % thr)
                continue
            if cmd == "/threshold":
                try:
                    v = float(rest[0])
                    assert 0.0 <= v <= 1.0
                    thr = v
                    print(f"  threshold -> {thr:.2f}")
                except (IndexError, ValueError, AssertionError):
                    print("  usage: /threshold 0.7   (a number between 0 and 1)")
                continue
            print(f"  unknown command {cmd!r}; try /help")
            continue

        label, p = classify(text, reject_threshold=thr, return_conf=True)
        print(f"filter> {label:6}  p_reject={p:.3f}  {_bar(p)}")


if __name__ == "__main__":
    main()
