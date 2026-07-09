from datagen_v3 import config


def test_models_are_claude_group():
    for v in config.MODELS.values():
        assert v.startswith("claude-group/")


def test_scale_has_smoke_and_full():
    assert set(config.SCALE) >= {"smoke", "full"}
    assert config.SCALE["smoke"]["accept_per_schema"] < config.SCALE["full"]["accept_per_schema"]


def test_max_seq_len_and_heldouts():
    assert config.MAX_SEQ_LEN == 1024
    assert len(config.HELDOUT_ATTACK_TECHNIQUES) >= 2


def test_gateway_env_names_and_default():
    assert "TFY_URL" in config.GATEWAY.base_url_env
    assert "TFY_API_KEY" in config.GATEWAY.key_env
    assert config.GATEWAY.default_base_url.startswith("https://")


def test_system_prompt_is_short_and_binary():
    assert "ACCEPT" in config.SYSTEM_PROMPT and "REJECT" in config.SYSTEM_PROMPT
