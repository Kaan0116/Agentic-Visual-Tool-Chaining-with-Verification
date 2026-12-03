"""verifiers/base.py ortak yardımcılarının testleri."""
import pytest

from common.types import Item
from verifiers.base import (closest_option, edit_distance, is_option_letter, normalize_answer, numbers_close,
                            option_text, parse_number, text_similarity, unverifiable)

OPTS = {"A": "9.1", "B": "14.9", "C": "12.8", "D": "10.5"}


def mc_item(options=OPTS):
    return Item(id="chart_1", image_path="x.jpg", question="q", answer="", category="chart",
                meta={"options": options})


def test_normalize_answer():
    assert normalize_answer("  Hello   World. ") == "hello world"
    assert normalize_answer("ＤＯＤＧＥＲＳ．ＣＯＭ") == "dodgers.com"  # tam genişlik -> NFKC
    assert normalize_answer("“天”") == "天"
    assert normalize_answer(None) == ""


@pytest.mark.parametrize("s,v", [("1,234.5", 1234.5), ("12.8%", 12.8), ("5 months", 5.0), ("-3", -3.0),
                                 ("$1,400", 1400.0), (".5", 0.5), ("abc", None), (7, 7.0), ("１３０", 130.0)])
def test_parse_number(s, v):
    assert parse_number(s) == v


def test_numbers_close():
    assert numbers_close("100", "104", rel_tol=0.05)
    assert not numbers_close("100", "110", rel_tol=0.05)
    assert numbers_close("12.8%", 12.8)
    assert not numbers_close("abc", 1)


def test_edit_distance_and_similarity():
    assert edit_distance("kitten", "sitting") == 3
    assert text_similarity("MH02DN6980", "MH02DN6980") == 1.0
    assert text_similarity("MH02DN6980", "MH02p.6980") == pytest.approx(0.8)
    assert text_similarity("Hello World", "helloworld") == 1.0
    assert text_similarity("", "") == 1.0


def test_option_letters():
    item = mc_item()
    for cand in ("B", "b", "(B)", "B.", "B. 14.9", " B "):
        assert is_option_letter(cand, item) == "B", cand
        assert option_text(cand, item) == "14.9"
    assert is_option_letter("Beijing", item) is None
    assert is_option_letter("E", item) is None
    assert option_text("14.9", item) == "14.9"
    free = Item(id="ocr_1", image_path="x", question="q", answer="", category="ocr")
    assert option_text("A", free) == "A"  # şıksız soruda harf olduğu gibi kalır


def test_closest_option():
    assert closest_option(12.6, OPTS) == "C"
    assert closest_option("about 9.0", OPTS) == "A"
    assert closest_option(50, OPTS) is None  # hiçbir şıkka yakın değil
    assert closest_option("6 month", {"A": "5 months", "B": "6 months"}) == "B"
    assert closest_option("Steamed dumplings", {"A": "Steamed dumplings", "B": "Fried rice"}) == "A"
    assert closest_option("x", {}) is None


def test_unverifiable():
    r = unverifiable("pie charts not supported", chart_type="pie")
    assert r.ok is False and r.evidence["unverifiable"] is True and r.evidence["chart_type"] == "pie"
