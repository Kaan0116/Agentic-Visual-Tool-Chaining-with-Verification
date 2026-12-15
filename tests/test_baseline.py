"""Baseline testleri: sahte (mock) LLM, API çağrısı yok."""
import json

import numpy as np

from baseline.baseline import answer, answer_full
from baseline.run_baseline import run_one
from common.dataset import format_question
from common.types import Item
from tests.mocks import mock_llm

IMG = np.zeros((20, 20, 3), np.uint8)


def item(options=None):
    return Item("counting_1", "", "How many dots?", "B", "counting", {"options": options} if options else {})


def cfg(reasoning=True):
    return {"llm": {"provider": "mock", "model": "mock-vlm"}, "baseline": {"reasoning": reasoning}}


def test_reasoning_mode_parses_json_and_uses_same_question_text(tmp_path):
    llm, resp = mock_llm([json.dumps({"thought": "I see 7 dots", "answer": "B"})], tmp_path)
    it = item({"A": "5", "B": "7"})
    ans, thought, _ = answer_full(it, image=IMG, llm=llm, config=cfg())
    assert ans == "B" and thought == "I see 7 dots"
    system, prompt, n_images = resp.prompts[0]
    assert n_images == 1
    assert format_question(it) in prompt  # ajanla birebir aynı soru metni (şıklar + harf kuralı)
    assert "option letter only" in system


def test_non_json_reply_uses_last_line_with_one_call(tmp_path):
    llm, resp = mock_llm(["Looking at it...\nB"], tmp_path)
    ans, thought, _ = answer_full(item({"A": "5", "B": "7"}), image=IMG, llm=llm, config=cfg())
    assert ans == "B" and len(resp.prompts) == 1  # yeniden sorma yok: tek atış


def test_direct_mode(tmp_path):
    llm, resp = mock_llm(["  42 "], tmp_path)
    assert answer(item(), image=IMG, llm=llm, config=cfg(reasoning=False)) == "42"
    assert "JSON" not in resp.prompts[0][1]


def test_run_one_records_usage(tmp_path):
    from common.images import save_image
    p = tmp_path / "x.png"
    save_image(p, IMG)
    llm, _ = mock_llm([json.dumps({"thought": "", "answer": "B"})], tmp_path)
    it = Item("counting_1", str(p), "How many?", "B", "counting", {"options": {"A": "1", "B": "2"}})
    r = run_one(it, llm, cfg())
    assert r.final_answer == "B" and r.stopped_by == "single_shot" and r.n_calls == 1
    assert r.steps[0].tool == "answer" and r.meta["mode"] == "baseline"


# ---------------------------------------------------------------- kesik gerekçe: kısa ikinci çağrı
def test_truncated_reasoning_falls_back_to_short_answer_call(tmp_path):
    import json as _json
    from baseline.baseline import answer_full
    from tests.mocks import make_item, mock_llm
    item = make_item(tmp_path, options={"A": "1", "B": "2", "C": "3", "D": "4"})
    truncated = '{"thought": "the bar looks like 48 but 48 is not an option, but the question asks for the total, but'
    llm, resp = mock_llm([truncated, "C"], tmp_path)
    ans, thought, _ = answer_full(item, llm=llm, config={"baseline": {"reasoning": True}})
    assert ans == "C" and "ikinci" in thought
    assert len(resp.prompts) == 2 and "ONLY the final answer" in resp.prompts[1][1]


def test_answer_field_is_read_from_incomplete_json_without_second_call(tmp_path):
    from baseline.baseline import answer_full
    from tests.mocks import make_item, mock_llm
    item = make_item(tmp_path, options={"A": "1", "B": "2"})
    llm, resp = mock_llm(['{"thought": "two bars", "answer": "B", "extra": '], tmp_path)
    ans, _, _ = answer_full(item, llm=llm, config={"baseline": {"reasoning": True}})
    assert ans == "B" and len(resp.prompts) == 1


def test_fallback_can_be_disabled(tmp_path):
    from baseline.baseline import answer_full
    from tests.mocks import make_item, mock_llm
    item = make_item(tmp_path)
    llm, resp = mock_llm(['{"thought": "long and cut'], tmp_path)
    answer_full(item, llm=llm, config={"baseline": {"reasoning": True, "fallback": False}})
    assert len(resp.prompts) == 1


def test_short_answer_cleanup():
    from baseline.baseline import _short_answer
    assert _short_answer("Answer: C") == "C"
    assert _short_answer('"TOM PALMER"\nextra') == "TOM PALMER"
    assert _short_answer('{"answer": "B"}') == "B"
