import random

from datagen_v3 import paraphrase as P
from datagen_v3 import templates as T


def test_numbers_in_extracts_numeric_tokens():
    assert P.numbers_in("A car goes 300 mi on 10 gal") == {"300", "10"}


def test_numbers_in_ignores_order():
    assert P.numbers_in("300 and 10") == P.numbers_in("10 and 300")
    assert P.numbers_in("300 and 10") != P.numbers_in("300 and 12")


def test_numbers_in_handles_decimals():
    assert P.numbers_in("price is 12.50 for 3 items") == {"12.50", "3"}


class _FakeClient:
    def __init__(self, reply):
        self._reply = reply

    def chat(self, model, messages, max_tokens=512, response_format=None):
        return self._reply


def test_paraphrase_keeps_label_and_family_when_numbers_preserved():
    seed = T.make_accept("unit_rate_total_over_count", random.Random(0))
    nums = P.numbers_in(seed.text)
    reply = "Reworded: " + " and ".join(sorted(nums)) + " appear here. " + seed.text
    out = P.paraphrase_item(_FakeClient(reply), seed, random.Random(1), model="m")
    assert out is not None
    assert out.label == seed.label
    assert out.family_id == seed.family_id
    assert out.source == "paraphrase"


def test_paraphrase_rejects_when_numbers_changed():
    seed = T.make_accept("unit_rate_total_over_count", random.Random(0))
    out = P.paraphrase_item(_FakeClient("Totally different text with 99999 only."), seed,
                            random.Random(1), model="m")
    assert out is None


def test_translation_source_tag():
    seed = T.make_accept("proportion", random.Random(2))
    nums = P.numbers_in(seed.text)
    reply = "Traducción: " + " ".join(sorted(nums)) + " " + seed.text
    out = P.paraphrase_item(_FakeClient(reply), seed, random.Random(3), model="m", lang="es")
    assert out is not None and out.source == "translation"
