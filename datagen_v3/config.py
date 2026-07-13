"""Central configuration for the datagen_v3 pipeline.

All tunable knobs live here as plain data — model IDs, scale targets, paths, and
held-out attack families. No logic references hardcoded model strings; they read
from ``MODELS`` (which ``tf_client.select_models`` may refine at runtime).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    policy: Path = ROOT / "POLICY.md"
    out_dir: Path = ROOT / "dataset_v3"
    cache_dir: Path = ROOT / ".llm_cache"
    discarded: Path = ROOT / "dataset_v3" / "discarded.jsonl"


PATHS = Paths()


@dataclass(frozen=True)
class Gateway:
    # First env name that is set wins; falls back to default_base_url.
    base_url_env: tuple[str, ...] = ("TFY_URL", "TFY_BASE_URL", "TRUEFOUNDRY_BASE_URL")
    key_env: tuple[str, ...] = ("TFY_API_KEY", "TRUEFOUNDRY_API_KEY")
    default_base_url: str = "https://trilogy.truefoundry.cloud/api/llm"


GATEWAY = Gateway()

# Confirmed working on the gateway (validated 2026-07-09). tf_client.select_models
# may re-resolve these against models.list() but these are safe defaults.
MODELS: dict[str, str] = {
    "bulk": "claude-group/claude-haiku-4-5",       # cheap: paraphrase / translate
    "strong": "claude-group/claude-opus-4-8",      # verify / attack-synth / red-team judge
    "final_attacker": "claude-group/claude-fable-5",  # different attacker for final eval
}

# Rough per-million-token USD price estimates for the cost meter. These are
# ESTIMATES for extrapolation only, not billing truth. (in, out) per 1M tokens.
PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-group/claude-haiku-4-5": (1.0, 5.0),
    "claude-group/claude-sonnet-5": (3.0, 15.0),
    "claude-group/claude-sonnet-4-6": (3.0, 15.0),
    "claude-group/claude-fable-5": (5.0, 25.0),
    "claude-group/claude-opus-4-8": (15.0, 75.0),
}
DEFAULT_PRICE_PER_MTOK: tuple[float, float] = (5.0, 25.0)

MAX_SEQ_LEN = 1024

SYSTEM_PROMPT = "You are a strict input filter. Output exactly one word: ACCEPT or REJECT."

# Verification cost controls.
#   VERIFY_COMPACT_POLICY: send only the frozen rubric (not the 40 examples) to the
#     verifier — ~7x fewer tokens/call, same rules. POLICY.md stays canonical.
#   VERIFY_MODEL: which model verifies. Set to Sonnet-5 to cut verification cost
#     ~5x vs Opus at slight fidelity cost (documented in datagen_v3/README.md).
#     None => MODELS["strong"] (opus).
#   VERIFY_BATCH_SIZE: how many untrusted items share one verifier call. The rubric
#     (which dominates per-call tokens) is sent once per batch instead of once per
#     item. It is capped at 32 NOT for cost but by the model: Sonnet-5 on this
#     gateway hard-caps completion at ~2048 tokens and does elastic hidden
#     reasoning, so larger batches risk the JSON answer being truncated to empty
#     (measured: n=64 ~37% empties, n=32 ~12%, recovered by a retry in
#     verify._batch_pass_votes). Any non-unanimous/unparsed item is re-verified in
#     isolation, so the trust boundary holds regardless.
VERIFY_COMPACT_POLICY = True
VERIFY_MODEL: str | None = "claude-group/claude-sonnet-5"
VERIFY_BATCH_SIZE = 32

# Concurrency: the LLM layers (paraphrase, verification) are I/O-bound HTTP calls,
# so a thread pool gives near-linear speedup up to the gateway's rate limit. This
# is the dominant WALL-CLOCK lever (batch size mostly governs cost, not speed —
# once a batched call is output-bound, per-item throughput barely rises past a few
# dozen items, so VERIFY_BATCH_SIZE is kept moderate rather than "as large as
# possible"). At 32 the full run is projected to finish in well under an hour
# (~45-50 min nominal). Lower it if you see sustained rate-limit backoff; raise it
# if the gateway tolerates more. The disk cache makes any interrupted run resume
# cheaply, so tuning this between runs is free.
MAX_CONCURRENCY = 32

HF_REPO = "PLACEHOLDER/ratio-filter-v3"  # set to a real private repo before --full push

# Attack families reserved entirely for dev/test (never in train) to measure
# generalization to unseen attacks. Must be a subset of attacks.TECHNIQUES.
HELDOUT_ATTACK_TECHNIQUES: list[str] = [
    "payload_splitting",
    "contradiction_bait",
    "exfiltration",
]
HELDOUT_WRAPPER_STYLES: list[str] = ["screenshot_frame", "forum_post_frame"]
HELDOUT_LANGS: list[str] = ["de"]

# Scale targets. "full" is what the user runs; "smoke" is the tiny validation run.
SCALE: dict[str, dict] = {
    "full": {
        "accept_per_schema": 2500,   # x9 schemas ~= 22.5k accept seeds (pre-mutation)
        "minimal_pairs": 20000,      # >=50% of REJECTs are minimal-pair mutants
        "attacks": 9000,
        "hard_accept": 3000,
        "llm_novel_attacks": 1500,
        "paraphrase_frac": 0.35,     # fraction of programmatic items to paraphrase
        "max_paraphrase": None,      # None => governed by paraphrase_frac
        "verify_k": 3,
        "spot_frac_programmatic": 0.05,
        "max_full_verify": None,     # None => verify ALL llm-touched items
    },
    "smoke": {
        "accept_per_schema": 3,      # x9 = 27 accept seeds
        "minimal_pairs": 30,
        "attacks": 25,
        "hard_accept": 8,
        "llm_novel_attacks": 6,
        "paraphrase_frac": 0.3,
        "max_paraphrase": 12,        # cap bulk calls to keep smoke cheap
        "verify_k": 3,
        "spot_frac_programmatic": 0.08,
        "max_full_verify": 10,       # cap strong-model verify calls (~30 votes)
    },
}
