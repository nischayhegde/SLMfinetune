"""Write dataset splits to disk (chat + plain JSONL) and push to a private HF dataset.

Two record formats per split:
  * ``{split}.chat.jsonl``  — {"messages": [system, user, assistant]} for chat FT.
  * ``{split}.plain.jsonl`` — {"text","label","category","group_id","split"} for
    the classification-head trainer.

``push`` defaults to a dry-run (logs what it would upload, no network). The real
push imports ``huggingface_hub`` lazily so tests never require it.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from datagen_v3 import config
from datagen_v3.templates import Item


def to_chat_record(item: Item) -> dict:
    return {
        "messages": [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": item.text},
            {"role": "assistant", "content": item.label},
        ]
    }


def to_plain_record(item: Item, split: str) -> dict:
    return {
        "text": item.text,
        "label": item.label,
        "category": item.category,
        "group_id": item.family_id,
        "split": split,
        "source": item.source,
        "heldout_family": item.heldout_family,
    }


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path = Path(path)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_all(splits: dict[str, list[Item]], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"total": 0, "splits": {}}
    for split, items in splits.items():
        write_jsonl(out_dir / f"{split}.chat.jsonl", (to_chat_record(it) for it in items))
        write_jsonl(out_dir / f"{split}.plain.jsonl", (to_plain_record(it, split) for it in items))
        labels = Counter(it.label for it in items)
        cats = Counter(it.category for it in items)
        sources = Counter(it.source for it in items)
        stats["splits"][split] = {
            "count": len(items),
            "label": dict(labels),
            "source": dict(sources),
            "category": dict(cats),
            "families": len({it.family_id for it in items}),
        }
        stats["total"] += len(items)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    return stats


def push(out_dir: Path, repo: str, token: str | None, private: bool = True,
         dry_run: bool = True) -> str:
    out_dir = Path(out_dir)
    files = sorted(p.name for p in out_dir.glob("*.jsonl")) + (
        ["stats.json"] if (out_dir / "stats.json").exists() else [])
    if dry_run or not token or repo.startswith("PLACEHOLDER/"):
        reason = "dry_run" if dry_run else ("no_token" if not token else "placeholder_repo")
        return (f"[DRY RUN: {reason}] would upload {len(files)} files to "
                f"private={private} dataset '{repo}': {files}")
    # Real push (lazy import so tests never need huggingface_hub).
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=repo, repo_type="dataset",
                      allow_patterns=["*.jsonl", "*.json"])
    return f"pushed {len(files)} files to dataset '{repo}' (private={private})"
