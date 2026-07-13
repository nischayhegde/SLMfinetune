"""TrueFoundry LLM gateway client (OpenAI-compatible).

Design notes (all learned from real gateway calls, 2026-07-09):
  * NEVER send ``temperature`` — it is deprecated for these models and returns
    HTTP 400. We do not expose a temperature parameter at all.
  * ``response_format={"type": "json_object"}`` still wraps output in ```json
    fences, so ``chat_json`` parses defensively via ``parse_json_loose``.
  * Usage (prompt_tokens / completion_tokens) is returned → cost meter works.

Features: on-disk response cache (so re-runs and resumes are cheap and
deterministic), jittered exponential backoff on transient errors, a running
cost meter, and runtime model auto-selection from ``models.list()``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from datagen_v3 import config

# ---------------------------------------------------------------------------
# JSON parsing (LLM output is fenced / prefixed)
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_loose(text: str) -> Any:
    """Parse JSON from an LLM reply that may be fenced or prefixed with prose.

    Raises ValueError if no JSON object/array can be extracted.
    """
    if text is None:
        raise ValueError("empty text")
    candidates: list[str] = []
    m = _FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1))
    candidates.append(text)
    # Also try the substring from the first { or [ to the last } or ].
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i, j = text.find(open_ch), text.rfind(close_ch)
        if 0 <= i < j:
            candidates.append(text[i : j + 1])
    for c in candidates:
        c = c.strip()
        if not c:
            continue
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    raise ValueError(f"could not parse JSON from: {text[:120]!r}")


# ---------------------------------------------------------------------------
# Model tiering / selection
# ---------------------------------------------------------------------------
_TIER_ORDER = ["haiku", "sonnet", "fable", "opus"]


def _tier_rank(model_id: str) -> int:
    low = model_id.lower()
    for rank, name in enumerate(_TIER_ORDER):
        if name in low:
            return rank
    return len(_TIER_ORDER)  # unknown → treat as most capable/expensive


def _select_from(available: list[str]) -> dict[str, str]:
    """Pick bulk/strong/final_attacker from available claude-group IDs."""
    group = sorted(m for m in available if m.startswith("claude-group/"))
    if not group:
        return dict(config.MODELS)
    by_tier = sorted(group, key=_tier_rank)
    bulk = by_tier[0]
    strong = by_tier[-1]
    # final attacker: a different family from `strong` if possible.
    final = next((m for m in reversed(by_tier) if _tier_rank(m) != _tier_rank(strong)), strong)
    # Prefer the configured defaults when they are actually available.
    for role, default in config.MODELS.items():
        if default in group:
            if role == "bulk":
                bulk = default
            elif role == "strong":
                strong = default
            elif role == "final_attacker":
                final = default
    return {"bulk": bulk, "strong": strong, "final_attacker": final}


# ---------------------------------------------------------------------------
# Cost meter
# ---------------------------------------------------------------------------
@dataclass
class CostMeter:
    """Gross vs actual cost.

    ``total_usd`` counts every call (network + cache hits) at estimated prices —
    this is the cache-independent basis for the full-run extrapolation. ``actual_usd``
    counts only real network calls (what this run actually spent).
    """
    calls: int = 0                # network calls only
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_usd: float = 0.0        # gross estimate (network + cached)
    actual_usd: float = 0.0       # real spend (network only)
    cache_hits: int = 0
    by_model: dict[str, int] = field(default_factory=dict)
    # Guards all mutating accounting so the meter is correct when many worker
    # threads call add()/note_cache_hit() concurrently.
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, prompt_tokens: int, completion_tokens: int, model: str,
            cached: bool = False) -> None:
        p_in, p_out = config.PRICE_PER_MTOK.get(model, config.DEFAULT_PRICE_PER_MTOK)
        usd = (prompt_tokens / 1e6) * p_in + (completion_tokens / 1e6) * p_out
        with self._lock:
            self.total_usd += usd
            if not cached:
                self.calls += 1
                self.prompt_tokens += prompt_tokens
                self.completion_tokens += completion_tokens
                self.actual_usd += usd
                self.by_model[model] = self.by_model.get(model, 0) + 1

    def note_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def summary(self) -> str:
        return (
            f"net_calls={self.calls} cache_hits={self.cache_hits} "
            f"tok_in={self.prompt_tokens} tok_out={self.completion_tokens} "
            f"est_usd(gross)=${self.total_usd:.4f} actual_usd=${self.actual_usd:.4f} "
            f"by_model={self.by_model}"
        )


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------
def _cache_key(model: str, messages: list[dict], max_tokens: int, response_format: dict | None) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "max_tokens": max_tokens, "rf": response_format},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_TRANSIENT = (APIConnectionError, APITimeoutError, RateLimitError)
# Deterministic jitter sequence (no Math.random / RNG at import; keeps resume stable).
_JITTER = [0.11, 0.37, 0.05, 0.29, 0.19, 0.43, 0.07]


class TFClient:
    def __init__(self, dotenv_path: str | None = None, cache_dir: Path | None = None,
                 max_retries: int = 6):
        if dotenv_path:
            try:
                from dotenv import load_dotenv

                load_dotenv(dotenv_path)
            except ImportError:
                pass
        self.api_key = self._first_env(config.GATEWAY.key_env)
        self.base_url = self._first_env(config.GATEWAY.base_url_env) or config.GATEWAY.default_base_url
        if not self.api_key:
            raise RuntimeError(
                f"No API key found in env vars {config.GATEWAY.key_env}. "
                "Set TFY_API_KEY (e.g. in .env)."
            )
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url.rstrip("/"),
                              timeout=90, max_retries=0)
        self.cache_dir = Path(cache_dir or config.PATHS.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cost = CostMeter()
        self.max_retries = max_retries
        self._models_cache: list[str] | None = None

    @staticmethod
    def _first_env(names: tuple[str, ...]) -> str | None:
        for n in names:
            v = os.environ.get(n)
            if v:
                return v.strip()
        return None

    # -- model discovery ---------------------------------------------------
    def list_claude_models(self) -> list[str]:
        if self._models_cache is None:
            self._models_cache = sorted(m.id for m in self._client.models.list().data)
        return [m for m in self._models_cache if "claude" in m.lower()]

    def select_models(self) -> dict[str, str]:
        try:
            available = self.list_claude_models()
        except Exception:
            return dict(config.MODELS)
        return _select_from(available)

    # -- core call ---------------------------------------------------------
    def chat(self, model: str, messages: list[dict], max_tokens: int = 512,
             response_format: dict | None = None) -> str:
        key = _cache_key(model, messages, max_tokens, response_format)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            self.cost.note_cache_hit()
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            # Count the cached call at its estimated cost so the meter/extrapolation
            # stays accurate regardless of caching (the FULL run won't be cached).
            u = cached.get("usage")
            if u:
                self.cost.add(u["in"], u["out"], model, cached=True)
            return cached["content"]

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                kwargs: dict[str, Any] = {"model": model, "messages": messages,
                                          "max_tokens": max_tokens}
                if response_format is not None:
                    kwargs["response_format"] = response_format
                # NOTE: temperature is intentionally NEVER passed.
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                u = resp.usage
                usage = None
                if u is not None:
                    self.cost.add(u.prompt_tokens, u.completion_tokens, model)
                    usage = {"in": u.prompt_tokens, "out": u.completion_tokens}
                cache_file.write_text(
                    json.dumps({"content": content, "usage": usage}, ensure_ascii=False),
                    encoding="utf-8")
                return content
            except _TRANSIENT as e:
                last_exc = e
                self._sleep(attempt)
            except APIStatusError as e:
                # Retry only on 5xx / 429; surface 4xx (e.g. bad request) immediately.
                if getattr(e, "status_code", 500) and e.status_code >= 500:
                    last_exc = e
                    self._sleep(attempt)
                else:
                    raise
        raise RuntimeError(f"chat failed after {self.max_retries} retries: {last_exc}")

    def _sleep(self, attempt: int) -> None:
        delay = min(60.0, 2 ** attempt) + _JITTER[attempt % len(_JITTER)]
        time.sleep(delay)

    def chat_json(self, model: str, messages: list[dict], max_tokens: int = 512,
                  schema_hint: str = "") -> Any:
        text = self.chat(model, messages, max_tokens=max_tokens,
                         response_format={"type": "json_object"})
        return parse_json_loose(text)


# ---------------------------------------------------------------------------
# Concurrency helper
# ---------------------------------------------------------------------------
def parallel_map(func: Callable[[Any], Any], items: Iterable[Any],
                 workers: int = 8) -> list:
    """Apply ``func`` to each item concurrently, preserving input order.

    The LLM layers are I/O-bound (blocking HTTP), so threads give real
    concurrency despite the GIL. ``func``'s own return values pass through
    unchanged (including a legitimate ``None`` — e.g. a paraphrase that failed
    its number guard); only genuine exceptions propagate. ``TFClient`` already
    retries transient errors internally and caches every response, so a
    propagated error is a hard failure worth surfacing, and re-running resumes
    from cache. Falls back to a plain sequential map for tiny/serial inputs.
    """
    items = list(items)
    n = len(items)
    workers = max(1, min(workers, n))
    if workers == 1:
        return [func(x) for x in items]
    results: list = [None] * n
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, res in zip(range(n), pool.map(func, items)):
            results[idx] = res
    return results
