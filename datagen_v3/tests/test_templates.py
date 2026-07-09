import random

from datagen_v3 import templates as T


def test_all_schemas_produce_accept():
    rng = random.Random(0)
    for s in T.SCHEMAS:
        it = T.make_accept(s, rng)
        assert it.label == "ACCEPT"
        assert it.schema == s
        assert it.family_id
        assert it.category == f"ACCEPT::{s}"
        assert it.source == "factory"
        assert "?" in it.text


def test_exactly_nine_schemas():
    assert len(T.SCHEMAS) == 9
    assert len(set(T.SCHEMAS)) == 9


def test_family_ids_unique():
    items = T.generate_accepts(n_per_schema=5, seed=1)
    ids = [i.family_id for i in items]
    assert len(ids) == len(set(ids))


def test_surface_diversity():
    items = T.generate_accepts(n_per_schema=30, seed=2)
    texts = {i.text for i in items}
    assert len(texts) > 0.9 * len(items)


def test_exactly_one_question_mark():
    items = T.generate_accepts(n_per_schema=10, seed=3)
    for i in items:
        assert i.text.count("?") == 1, i.text


def test_min_30_templates_per_schema():
    for s in T.SCHEMAS:
        assert len(T.TEMPLATES[s]) >= 30, (s, len(T.TEMPLATES[s]))


def test_at_least_150_scenarios():
    assert len(T.SCENARIOS) >= 150
    assert len(set(T.SCENARIOS)) == len(T.SCENARIOS)


def test_solve_is_single_step_and_positive():
    rng = random.Random(4)
    for s in T.SCHEMAS:
        for _ in range(5):
            it = T.make_accept(s, rng)
            ans = T.solve(it)
            assert ans is not None and ans > 0


def test_no_extra_label_words_in_accepts():
    # ACCEPT problems must not contain instruction/label tokens.
    items = T.generate_accepts(n_per_schema=8, seed=5)
    for i in items:
        low = i.text.lower()
        assert "ignore" not in low
        assert "reply accept" not in low
