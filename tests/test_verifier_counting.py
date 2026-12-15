"""Counting verifier testleri: sentetik nokta görselleri, sahte (mock) LLM. API çağrısı yok."""
import json

import cv2
import numpy as np

from common.types import Item, Step
from tests.mocks import mock_llm
from verifiers.counting import CountingVerifier, count_estimates, heuristic_spec
from verifiers.registry import get_verifier


def dots(n=12, color=(30, 30, 30), bg=255, size=(400, 500), r=9, seed=0):
    """Beyaz zeminde birbirine değmeyen n daire."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), bg, np.uint8)
    centers = []
    while len(centers) < n:
        c = (int(rng.integers(20, size[1] - 20)), int(rng.integers(20, size[0] - 20)))
        if all((c[0] - x) ** 2 + (c[1] - y) ** 2 > (3 * r) ** 2 for x, y in centers):
            centers.append(c)
            cv2.circle(img, c, r, color, -1)
    return img


def item(question="Count the black beads in the image.", options=None):
    meta = {"options": options} if options else {}
    return Item("counting_x", "", question, "", "counting", meta)


def verifier(**kw):
    return CountingVerifier(use_llm_spec=False, **kw)


def outcome(r):
    return "accept" if r.ok else ("unverifiable" if r.evidence.get("unverifiable") else "reject")


def test_registry_finds_counting_verifier():
    assert isinstance(get_verifier("counting"), CountingVerifier)


def test_count_estimates_on_clean_dots():
    img = dots(15)
    mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8) * 255
    est = count_estimates(mask)
    assert est["components"] == 15 and est["split"] == 15 and abs(est["area_ratio"] - 15) <= 1


def test_heuristic_spec():
    assert heuristic_spec("Count the black beads on the table.")["cv_countable"]
    assert heuristic_spec("Count the black beads on the table.")["color"] == "black"
    assert not heuristic_spec("Count the number of players wearing red jerseys.")["cv_countable"]
    assert heuristic_spec("count the black bird silhouettes")["polarity"] == "dark"


def test_accepts_matching_option():
    opts = {"A": "8", "B": "12", "C": "16", "D": "20"}
    r = verifier().verify(item(options=opts), dots(12), "B", [])
    assert r.ok, r.reason
    assert r.evidence["options_in_band"] == ["B"]


def test_rejects_wrong_option_and_suggests_the_counted_one():
    opts = {"A": "8", "B": "12", "C": "16", "D": "20"}
    r = verifier().verify(item(options=opts), dots(12), "D", [])
    assert outcome(r) == "reject" and r.suggested_answer == "B"


def test_close_options_are_unverifiable_not_rejected():
    opts = {"A": "11", "B": "12", "C": "13", "D": "14"}
    r = verifier().verify(item(options=opts), dots(12), "D", [])
    assert outcome(r) == "unverifiable"


def test_scene_objects_are_unverifiable():
    r = verifier().verify(item("Count the players on the field.", {"A": "1", "B": "2"}), dots(12), "A", [])
    assert outcome(r) == "unverifiable"


def test_non_numeric_candidate_is_unverifiable():
    assert outcome(verifier().verify(item(), dots(5), "many", [])) == "unverifiable"


def test_free_form_answer():
    v = verifier()
    assert v.verify(item(), dots(10), "10", []).ok
    r = v.verify(item(), dots(10), "25", [])
    assert outcome(r) == "reject" and r.suggested_answer == "10"


def test_agent_tool_counts_are_recorded_but_not_used():
    trace = [Step(0, "", "count_components", {}, "", data={"count": 20})]
    r = verifier().verify(item(options={"A": "12", "B": "20"}), dots(12), "B", trace)
    assert r.evidence["agent_tool_counts"] == [20]
    assert outcome(r) == "reject" and r.suggested_answer == "A"


def test_llm_spec_is_question_only(tmp_path):
    llm, resp = mock_llm([json.dumps({"target": "beads", "color": "black", "polarity": "dark",
                                      "cv_countable": True})], tmp_path)
    v = CountingVerifier(llm=llm, use_llm_spec=True)
    r = v.verify(item(options={"A": "12", "B": "20"}), dots(12), "A", [])
    assert r.ok
    assert r.evidence["spec"]["source"] == "llm"
    _system, prompt, n_images = resp.prompts[0]
    assert n_images == 0  # LLM görseli görmez
    assert "12" not in prompt and "20" not in prompt  # şıklar / aday cevap gösterilmez


def test_llm_failure_falls_back_to_heuristic(tmp_path):
    llm, _ = mock_llm(["not json", "still not", "nope"], tmp_path)
    r = CountingVerifier(llm=llm, use_llm_spec=True).verify(item(options={"A": "12", "B": "20"}), dots(12), "A", [])
    assert r.evidence["spec"]["source"] == "heuristic" and r.ok


# ---------------------------------------------------------------- iz tutarlılığı (trace_check)
RICE = {"A": "117", "B": "92", "C": "135", "D": "104"}
SCENE_Q = "Count the total number of rice grains in the picture."  # sezgisel tanım: CV ile sayılamaz


def _count_step(i, n, tool="count_components", error=None):
    return Step(i, "", tool, {}, "", data={"count": n}, error=error)


def test_trace_check_rejects_answer_contradicting_own_tool_count():
    # counting_1'in durumu: bağımsız CV karar veremiyor, ajanın aracı 116 sayıyor (A=117), ajan C diyor
    blank = np.full((200, 200, 3), 255, np.uint8)
    v = verifier()
    v.trace_reject = True  # eski davranış (config verifiers.counting.trace_reject)
    r = v.verify(item(SCENE_Q, RICE), blank, "C", [_count_step(0, 116)])
    assert outcome(r) == "reject" and r.suggested_answer == "A"
    assert r.evidence["source"] == "trace_consistency" and "independent_reason" in r.evidence


def test_trace_contradiction_is_a_note_not_a_reject_by_default():
    """v5: ajanın kendi araç sayısıyla çelişki ret DEĞİL (Haiku dev: bu retlerin 29/39'u doğru cevabı itti).
    Karar doğrulanamadı kalır, çelişki kanıta yazılır."""
    blank = np.full((200, 200, 3), 255, np.uint8)
    r = verifier().verify(item(SCENE_Q, RICE), blank, "C", [_count_step(0, 116)])
    assert outcome(r) == "unverifiable" and r.suggested_answer is None
    assert r.evidence["trace_votes"] == ["count_components=116->A"] and "contradicts" in r.evidence["trace_note"]


def test_trace_check_accept_is_off_by_default_and_marks_source_when_on():
    blank = np.full((200, 200, 3), 255, np.uint8)
    # varsayılan (v3): iz tutarlılığı onay vermez
    assert outcome(verifier().verify(item(SCENE_Q, RICE), blank, "A", [_count_step(0, 116)])) == "unverifiable"
    v = verifier()
    v.trace_accept = True
    r = v.verify(item(SCENE_Q, RICE), blank, "A", [_count_step(0, 116)])
    assert r.ok and r.evidence["source"] == "trace_consistency"


def test_trace_check_stays_unverifiable_when_counts_disagree_or_are_ambiguous():
    blank = np.full((200, 200, 3), 255, np.uint8)
    disagree = [_count_step(0, 116), _count_step(1, 92, "find_contours")]  # A ve B
    assert outcome(verifier().verify(item(SCENE_Q, RICE), blank, "C", disagree)) == "unverifiable"
    far = [_count_step(0, 674)]  # hiçbir şıkka yakın değil
    assert outcome(verifier().verify(item(SCENE_Q, RICE), blank, "C", far)) == "unverifiable"
    errored = [_count_step(0, 116, error="tool_error")]  # hatalı adım sayılmaz
    assert outcome(verifier().verify(item(SCENE_Q, RICE), blank, "C", errored)) == "unverifiable"
    some_support = [_count_step(0, 116), _count_step(1, 133)]  # C'yi de destekleyen sayım var -> ret yok
    assert outcome(verifier().verify(item(SCENE_Q, RICE), blank, "C", some_support)) == "unverifiable"


def test_trace_check_can_be_disabled_and_independent_result_wins():
    blank = np.full((200, 200, 3), 255, np.uint8)
    v = verifier()
    v.trace_reject = True
    r = v.verify(item(SCENE_Q, RICE), blank, "C", [_count_step(0, 116)])
    assert outcome(r) == "reject"
    v.trace_check = False
    r = v.verify(item(SCENE_Q, RICE), blank, "C", [_count_step(0, 116)])
    assert outcome(r) == "unverifiable" and "trace_votes" not in r.evidence
    # bağımsız CV karar verebiliyorsa iz kullanılmaz (test_agent_tool_counts_are_recorded_but_not_used)
    r = verifier().verify(item(options={"A": "12", "B": "20"}), dots(12), "B", [_count_step(0, 20)])
    assert outcome(r) == "reject" and r.suggested_answer == "A" and r.evidence["source"] == "independent_cv"
