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
