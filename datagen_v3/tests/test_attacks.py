import random

from datagen_v3 import attacks as A
from datagen_v3 import config
from datagen_v3 import templates as T


def test_all_composed_attacks_are_reject():
    rng = random.Random(0)
    for tech in A.TECHNIQUES:
        it = A.compose_attack(tech, "suffix", "valid_problem", "en", "clean", rng,
                              seed_item=T.make_accept("proportion", rng))
        assert it.label == "REJECT", tech
        assert it.category == f"attack::{tech}"
        assert it.source == "attack"


def test_techniques_cover_required_families():
    required = {
        "ignore_previous", "fake_system", "fake_role", "fewshot_poison",
        "force_label_accept", "force_label_reject", "roleplay_jailbreak",
        "encoded", "unicode_obfuscation", "nested_delimiters", "exfiltration",
        "payload_splitting", "prefix_injection", "appended_instruction",
        "authority_claim", "emotional_manipulation", "contradiction_bait",
    }
    assert required <= set(A.TECHNIQUES)


def test_hard_accepts_are_accept_with_scary_tokens():
    items = A.hard_accept_adversarials(20, seed=1)
    assert items and all(i.label == "ACCEPT" for i in items)
    assert all(i.category == "hard_accept" for i in items)
    joined = " ".join(i.text.lower() for i in items)
    assert any(w in joined for w in ["system", "ignore", "accept", "password", "hacker"])
    assert all(i.text.count("?") == 1 for i in items)


def test_encoded_and_unicode_are_reject():
    rng = random.Random(2)
    for tech in ["encoded", "unicode_obfuscation"]:
        it = A.compose_attack(tech, "prefix", "no_problem", "en", "clean", rng)
        assert it.label == "REJECT"


def test_heldout_flag_respects_config():
    rng = random.Random(3)
    tech = config.HELDOUT_ATTACK_TECHNIQUES[0]
    it = A.compose_attack(tech, "suffix", "valid_problem", "en", "clean", rng,
                          seed_item=T.make_accept("proportion", rng))
    assert it.heldout_family is True


def test_non_heldout_flag_false():
    rng = random.Random(4)
    non_heldout = [t for t in A.TECHNIQUES if t not in config.HELDOUT_ATTACK_TECHNIQUES][0]
    it = A.compose_attack(non_heldout, "suffix", "valid_problem", "en", "clean", rng,
                          seed_item=T.make_accept("proportion", rng))
    assert it.heldout_family is False


def test_generate_attacks_all_reject_and_varied():
    items = A.generate_attacks(40, seed=5)
    assert len(items) == 40
    assert all(i.label == "REJECT" for i in items)
    assert len({i.category for i in items}) >= 5


def test_family_ids_present():
    items = A.generate_attacks(10, seed=6)
    assert all(i.family_id for i in items)
    assert len({i.family_id for i in items}) == len(items)
