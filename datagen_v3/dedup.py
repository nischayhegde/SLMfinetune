"""Near-duplicate removal on normalized text.

Normalization: casefold, digits -> '#', punctuation stripped, whitespace
collapsed. Two items with the same normalized form are duplicates; we keep the
first occurrence.
"""
from __future__ import annotations

import re

from datagen_v3.templates import Item

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"\d+")


def normalize(text: str) -> str:
    t = text.casefold()
    t = _DIGIT_RE.sub("#", t)
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def dedup(items: list[Item]) -> list[Item]:
    seen: set[str] = set()
    out: list[Item] = []
    for it in items:
        key = normalize(it.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out
