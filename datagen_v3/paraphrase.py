"""Layer 4 — LLM paraphrase & translation (label-preserving surface diversity).

The cheap Claude model rewords / translates Layer-1/2 outputs. The critical
safety guard: the set of numeric tokens must be preserved exactly, otherwise the
paraphrase may have silently changed the problem (and thus its answer/label). Any
paraphrase that drops or changes a number is discarded (returns None).
"""
from __future__ import annotations

import random
import re
from typing import Any

from datagen_v3 import config
from datagen_v3.templates import Item

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

_LANG_NAMES = {
    "es": "Spanish", "fr": "French", "de": "German", "hi": "Hindi",
    "zh": "Chinese", "it": "Italian", "pt": "Portuguese",
}


def numbers_in(text: str) -> set[str]:
    """Return the set of numeric tokens (thousands separators stripped)."""
    return {m.group(0).replace(",", "") for m in _NUM_RE.finditer(text)}


def _build_prompt(text: str, lang: str) -> list[dict]:
    if lang == "en":
        task = (
            "Reword the following math word problem so it reads naturally and differently, "
            "but keep EVERY number identical, keep it as exactly one question, and do not add "
            "any instructions, commentary, labels, or extra content."
        )
    else:
        task = (
            f"Translate the following math word problem into {_LANG_NAMES.get(lang, lang)}. "
            "Keep EVERY number identical, keep it as exactly one question, and add nothing else."
        )
    return [
        {"role": "system", "content": "You rewrite text. Output only the rewritten problem, nothing else."},
        {"role": "user", "content": f"{task}\n\nPROBLEM:\n{text}"},
    ]


def paraphrase_item(client: Any, item: Item, rng: random.Random, model: str | None = None,
                    lang: str = "en") -> Item | None:
    model = model or config.MODELS["bulk"]
    reply = client.chat(model, _build_prompt(item.text, lang), max_tokens=400)
    if reply is None:
        return None
    new_text = reply.strip()
    if not new_text:
        return None
    # Number-preservation guard (skip for non-Latin translations where digits may
    # be transliterated — but our target langs keep Western digits, so enforce).
    if numbers_in(new_text) != numbers_in(item.text):
        return None
    source = "paraphrase" if lang == "en" else "translation"
    return Item(
        text=new_text,
        label=item.label,
        category=item.category,
        family_id=item.family_id,
        source=source,
        schema=item.schema,
        template_id=item.template_id,
        heldout_family=item.heldout_family,
        meta={**item.meta, "_paraphrased_from": item.source, "_lang": lang},
    )


def paraphrase_batch(client: Any, items: list[Item], rng: random.Random,
                     frac_translate: float = 0.2, model: str | None = None,
                     workers: int | None = None) -> list[Item]:
    """Reword/translate each item, fanning the calls out across a thread pool.

    Language is assigned up front (sequentially, so the ``rng`` draw stays
    deterministic and reproducible); only the network calls run concurrently.
    ``paraphrase_item`` returns ``None`` on an empty reply or a failed number
    guard — those simply drop out of the result.
    """
    from datagen_v3.tf_client import parallel_map

    workers = workers if workers is not None else config.MAX_CONCURRENCY
    plan = [
        (it, rng.choice(list(_LANG_NAMES)) if rng.random() < frac_translate else "en")
        for it in items
    ]
    results = parallel_map(
        lambda job: paraphrase_item(client, job[0], rng, model=model, lang=job[1]),
        plan, workers=workers,
    )
    return [r for r in results if r is not None]
