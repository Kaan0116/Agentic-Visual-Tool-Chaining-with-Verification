from common.types import Item
from eval.normalize import answers_match


def _choice(answer, options, category="counting"):
    return Item("q1", "", "q", answer, category, {"options": options})


def test_letter_forms():
    item = _choice("B", {"A": "6", "B": "7", "C": "8", "D": "9"})
    for pred in ("b", "B.", "B)", "(B)", "Answer: B"):
        assert answers_match(item, pred)


def test_option_text_numeric_tolerance():
    item = _choice("C", {"A": "9.1", "B": "14.9", "C": "17.730", "D": "10.5"}, "chart")
    assert answers_match(item, "17.73")
    assert not answers_match(item, "14.9")


def test_months_stay_text():
    item = _choice(
        "A",
        {"A": "5 months", "B": "6 months", "C": "5.5 months", "D": "6.5 months"},
        "chart",
    )
    assert answers_match(item, "5 months")
    assert answers_match(item, "5  Months")
    assert not answers_match(item, "5")
    assert not answers_match(item, "5.5 months")


def test_letter_and_text_conflict():
    item = _choice("C", {"A": "9.1", "B": "14.9", "C": "12.8", "D": "10.5"}, "chart")
    assert answers_match(item, "C. 12.8")
    assert answers_match(item, "12.8")
    assert not answers_match(item, "C. 9.1")


def test_ambiguous_option_text_does_not_match():
    item = _choice("A", {"A": "7", "B": "7", "C": "8", "D": "9"})
    assert not answers_match(item, "7")


def test_gold_letter_matches_unique_option_text():
    item = _choice("B", {"A": "6", "B": "7", "C": "8", "D": "9"})
    assert answers_match(item, "7")
    assert not answers_match(item, "6")


def test_ocr_case_and_whitespace():
    item = Item("ocr_2", "", "q", "A1329B", "ocr")
    assert answers_match(item, "a1329b")
    assert answers_match(item, "  A1329B  ")
    assert not answers_match(item, "A")
    assert not answers_match(item, "A 1329 B")


def test_ocr_number_and_unit():
    item = Item("ocr_3", "", "q", "8", "ocr")
    assert answers_match(item, "8.0")
    assert not answers_match(item, "9")
    assert not answers_match(item, "8 px")
    assert not answers_match(item, "8%")

    px = Item("ocr_x", "", "q", "8 px", "ocr")
    assert answers_match(px, "8px")
    assert answers_match(px, "8.0 px")
    assert not answers_match(px, "8%")
    assert not answers_match(px, "8")


def test_date_is_not_rewritten():
    item = Item("ocr_4", "", "q", "1994-12-18 to 2000-12-18", "ocr")
    assert answers_match(item, "1994-12-18  to   2000-12-18")
    assert not answers_match(item, "1994-12-18 - 2000-12-18")


def test_plate_is_not_split_into_a_letter():
    item = Item("ocr_2", "", "q", "A1329B", "ocr")
    assert not answers_match(item, "B")
    choice = _choice("A", {"A": "117", "B": "92", "C": "135", "D": "104"})
    assert not answers_match(choice, "A1329B")


def test_more_letter_forms():
    item = _choice("C", {"A": "9.1", "B": "14.9", "C": "12.8", "D": "10.5"}, "chart")
    for pred in ("The answer is C", "The answer is C.", "Final answer: C", "Option C", "option c",
                 "**C**", "`C`", "The answer is (C)", "Answer: option C"):
        assert answers_match(item, pred), pred
    for pred in ("The answer is B", "Option A", "**B**", "C or D", "Cats"):
        assert not answers_match(item, pred), pred


def test_list_gold_accepts_any_alternative():
    """ocr_43: altın cevap bir liste; herhangi bir öğe doğru sayılır."""
    item = Item("ocr_43", "", "q", "['Steamed Pork Dumplinp','xiao long bao']", "ocr")
    assert answers_match(item, "xiao long bao")
    assert answers_match(item, "Steamed Pork Dumplinp")
    assert not answers_match(item, "Steamed Pork Dumplings")  # altın cevaptaki yazım hatası korunur


def test_wrapping_quotes_markdown_and_final_period():
    item = Item("ocr_19", "", "q", "130", "ocr")
    for pred in ("130.", '"130"', "**130**", "`130`", "“130”"):
        assert answers_match(item, pred), pred
    assert not answers_match(item, "130 cm")  # birim farkı hâlâ farklı cevap
    assert not answers_match(item, "1300")


def test_normalize_answer_is_shared_with_verifiers():
    from eval.normalize import normalize_answer
    from verifiers.base import normalize_answer as verifier_normalize
    assert normalize_answer('  "Art  Exhibitions." ') == "art exhibitions"
    assert verifier_normalize("**Nikolaikirche**") == normalize_answer("**Nikolaikirche**")


def test_only_matched_wrappers_are_stripped():
    for gold, pred in (("5*", "5"), ("_id", "id"), ("'tis", "tis"), ("x", "x*"), ("2*3*", "2*3")):
        assert not answers_match(Item("o", "", "q", gold, "ocr"), pred), (gold, pred)
    assert answers_match(Item("o", "", "q", "5*", "ocr"), "5*")


def test_empty_prediction_never_matches():
    for gold in (".", "''", "['a', '']", ""):
        assert not answers_match(Item("o", "", "q", gold, "ocr"), "")
        assert not answers_match(Item("o", "", "q", gold, "ocr"), "   ")


def test_single_element_list_gold():
    item = Item("o", "", "q", "['a']", "ocr")
    assert answers_match(item, "a") and answers_match(item, "['a']")


def test_non_string_inputs_do_not_crash():
    choice = _choice("C", {"A": "1", "B": "2", "C": "5", "D": "9"})
    assert answers_match(choice, 5)  # option text 5 -> C
    assert not answers_match(choice, None)
    assert answers_match(Item("o", "", "q", 5, "ocr"), "5")


def test_verifier_similarity_keeps_end_punctuation_rule():
    from verifiers.base import text_similarity
    assert text_similarity("hello!", "hello") == 1.0
    assert text_similarity("hello,", "hello") == 1.0
