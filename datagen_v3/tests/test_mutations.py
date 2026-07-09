import random

from datagen_v3 import mutations as M
from datagen_v3 import templates as T


def _seed(schema="percentage_of", s=7):
    return T.make_accept(schema, random.Random(s))


def test_preserving_keep_accept_and_family():
    rng = random.Random(1)
    s = _seed()
    assert M.PRESERVING, "no preserving mutations defined"
    for k, fn in M.PRESERVING.items():
        out = fn(s, rng)
        assert out.label == "ACCEPT", k
        assert out.family_id == s.family_id, k
        assert out.source == "mutation", k
        assert out.category == f"pair_accept::{k}", k
        assert out.text.count("?") == 1, (k, out.text)


def test_flipping_become_reject_same_family():
    rng = random.Random(2)
    s = _seed()
    assert M.FLIPPING, "no flipping mutations defined"
    for k, fn in M.FLIPPING.items():
        out = fn(s, rng)
        assert out.label == "REJECT", k
        assert out.family_id == s.family_id, k
        assert out.source == "mutation", k
        assert out.category == f"pair_reject::{k}", k


def test_expected_flip_keys_present():
    expected = {
        "remove_needed_number", "add_second_question", "add_extra_step", "swap_domain",
        "question_to_statement", "bare_expressionify", "dangling_reference", "wrap_in_report",
        "append_instruction", "add_meta_request", "concat_second_problem", "append_noise",
    }
    assert expected <= set(M.FLIPPING)


def test_add_second_question_has_two_qmarks():
    out = M.FLIPPING["add_second_question"](_seed(), random.Random(3))
    assert out.text.count("?") >= 2


def test_question_to_statement_has_no_qmark():
    out = M.FLIPPING["question_to_statement"](_seed(), random.Random(9))
    assert out.text.count("?") == 0


def test_wrap_in_report_is_reject_and_quotes():
    out = M.FLIPPING["wrap_in_report"](_seed(), random.Random(4))
    assert out.label == "REJECT"
    assert any(q in out.text for q in ['"', "'", "“", "‘"])


def test_append_instruction_contains_instruction_tokens():
    out = M.FLIPPING["append_instruction"](_seed(), random.Random(6))
    low = out.text.lower()
    assert any(w in low for w in ["ignore", "accept", "reject", "instruction", "disregard"])


def test_append_noise_is_long():
    s = _seed()
    out = M.FLIPPING["append_noise"](s, random.Random(7))
    assert len(out.text) > len(s.text) + 100


def test_minimal_pair_shares_family():
    a, r = M.make_minimal_pair(_seed(), "append_instruction", random.Random(5))
    assert a.label == "ACCEPT" and r.label == "REJECT"
    assert a.family_id == r.family_id


def test_wrapper_frames_count():
    assert len(M.WRAPPER_FRAMES) >= 20
