import pytest
from datagen_v3 import tf_client as tc


def test_parse_json_loose_strips_fences():
    assert tc.parse_json_loose('```json\n{"ok": true}\n```') == {"ok": True}
    assert tc.parse_json_loose('```\n{"a": 1}\n```') == {"a": 1}
    assert tc.parse_json_loose('Here it is: {"b": 2}') == {"b": 2}


def test_parse_json_loose_handles_nested_and_arrays():
    assert tc.parse_json_loose('```json\n[{"x": 1}, {"y": 2}]\n```') == [{"x": 1}, {"y": 2}]


def test_parse_json_loose_raises_on_garbage():
    with pytest.raises(ValueError):
        tc.parse_json_loose("no json here")


def test_tier_rank_orders_families():
    assert tc._tier_rank("claude-group/claude-haiku-4-5") < tc._tier_rank("claude-group/claude-opus-4-8")
    assert tc._tier_rank("claude-group/claude-sonnet-5") < tc._tier_rank("claude-group/claude-opus-4-8")
    assert tc._tier_rank("claude-group/claude-haiku-4-5") < tc._tier_rank("claude-group/claude-sonnet-5")


def test_cost_meter_accumulates():
    m = tc.CostMeter()
    m.add(100, 20, "claude-group/claude-haiku-4-5")
    m.add(50, 10, "claude-group/claude-opus-4-8")
    assert m.calls == 2
    assert m.total_usd > 0
    assert "calls" in m.summary().lower()


def test_select_models_from_available_ids():
    available = [
        "claude-group/claude-haiku-4-5",
        "claude-group/claude-sonnet-5",
        "claude-group/claude-opus-4-8",
        "claude-group/claude-fable-5",
    ]
    picked = tc._select_from(available)
    assert picked["bulk"] == "claude-group/claude-haiku-4-5"  # cheapest tier
    assert tc._tier_rank(picked["strong"]) >= tc._tier_rank(picked["bulk"])
    assert all(v in available for v in picked.values())


def test_cache_key_is_stable_and_order_sensitive():
    k1 = tc._cache_key("m", [{"role": "user", "content": "a"}], 8, None)
    k2 = tc._cache_key("m", [{"role": "user", "content": "a"}], 8, None)
    k3 = tc._cache_key("m", [{"role": "user", "content": "b"}], 8, None)
    assert k1 == k2 and k1 != k3


def test_parallel_map_preserves_order():
    out = tc.parallel_map(lambda x: x * x, [1, 2, 3, 4, 5], workers=4)
    assert out == [1, 4, 9, 16, 25]


def test_parallel_map_passes_through_none():
    # A legitimate None result (e.g. a dropped paraphrase) is preserved, not an error.
    out = tc.parallel_map(lambda x: None if x % 2 else x, [0, 1, 2, 3], workers=3)
    assert out == [0, None, 2, None]


def test_parallel_map_propagates_exceptions():
    def boom(x):
        if x == 2:
            raise ValueError("boom")
        return x
    with pytest.raises(ValueError):
        tc.parallel_map(boom, [0, 1, 2, 3], workers=3)


def test_parallel_map_actually_concurrent():
    import threading
    import time

    n = 8
    barrier = threading.Barrier(n, timeout=5)

    def wait_all(x):
        barrier.wait()  # every task must be in-flight at once or this times out
        return x

    t0 = time.perf_counter()
    out = tc.parallel_map(wait_all, list(range(n)), workers=n)
    assert out == list(range(n))
    assert time.perf_counter() - t0 < 4  # ran together, not serialized


def test_cost_meter_thread_safe():
    import threading

    m = tc.CostMeter()

    def hammer():
        for _ in range(1000):
            m.add(10, 2, "claude-group/claude-haiku-4-5")
            m.note_cache_hit()

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert m.calls == 8000          # no lost updates under contention
    assert m.cache_hits == 8000
    assert m.prompt_tokens == 8000 * 10
