import numpy as np

from agent.executor import ToolExecutor
from agent.planner import Planner
from common.types import Item, Step, VerifyResult
from tests.mocks import MockCountTool, MockCropTool, mock_llm

IMG = np.zeros((40, 50, 3), np.uint8)
ITEM = Item("x", "", "How many?", "", "counting", {"options": {"A": "3", "B": "7"}})


def _decide(responses, tmp_path, **kw):
    llm, resp = mock_llm(responses, tmp_path)
    ex = ToolExecutor([MockCountTool(), MockCropTool()])
    d = Planner(llm).decide(ITEM, IMG, None, kw.pop("steps", []), ex.specs(), ex.validate, **kw)
    return d, resp


def test_valid_tool_call(tmp_path):
    d, resp = _decide([{"thought": "count", "action": "call_tool", "tool": "count_blobs",
                        "params": {"threshold": "128"}}], tmp_path)
    assert d.valid and d.tool == "count_blobs" and d.params == {"threshold": 128}
    system, prompt, n_img = resp.prompts[0]
    assert '"action"' in system and "count_blobs" in prompt and "A. 3" in prompt and n_img == 1


def test_tool_name_as_action_is_accepted(tmp_path):
    """Küçük modeller {"action": "<araç>"} yazıyor: yeniden sormadan araç çağrısı sayılır."""
    d, resp = _decide([{"action": "count_blobs", "params": {"threshold": 9}}], tmp_path)
    assert d.valid and d.tool == "count_blobs" and d.params == {"threshold": 9} and len(resp.prompts) == 1
    d, _ = _decide([{"action": "count_blobs", "tool": "crop", "params": {}}], tmp_path)
    assert not d.valid  # çelişkili: tahmin edilmez


def test_invalid_tool_then_fixed(tmp_path):
    d, resp = _decide([{"action": "call_tool", "tool": "zoom", "params": {}},
                       {"action": "answer", "answer": "B"}], tmp_path)
    assert d.valid and d.answer == "B" and d.n_attempts == 2
    assert "bilinmeyen araç" in resp.prompts[1][1] and "INVALID" in resp.prompts[1][1]


def test_invalid_twice_marks_step_invalid(tmp_path):
    d, resp = _decide([{"action": "call_tool", "tool": "crop", "params": {"x": 1}}], tmp_path)
    assert not d.valid and "parametre hataları" in d.error and len(resp.prompts) == 2


def test_final_step_forbids_tools(tmp_path):
    d, resp = _decide([{"action": "call_tool", "tool": "count_blobs", "params": {"threshold": 1}},
                       {"action": "answer", "answer": "A"}], tmp_path, final_step=True)
    assert d.valid and d.action == "answer"
    assert "LAST step" in resp.prompts[0][1]


def test_history_and_feedback_in_prompt(tmp_path):
    steps = [Step(0, "count it", "count_blobs", {"threshold": 100}, "found 7 blobs", data={"count": 7}),
             Step(1, "answer", "answer", {"answer": "A"}, "",
                  verifier=VerifyResult(False, "tool counted 7", suggested_answer="B"))]
    d, resp = _decide([{"action": "answer", "answer": "B"}], tmp_path, steps=steps,
                      feedback=["Your answer 'A' was REJECTED"])
    prompt = resp.prompts[0][1]
    assert "found 7 blobs" in prompt and "REJECTED" in prompt and "suggested: 'B'" in prompt


def test_answer_format_rules():
    from agent.planner import normalize_answer_format
    opts = {"A": "9.1", "B": "14.9", "C": "12.8", "D": "10.5"}
    assert normalize_answer_format("C", opts) == ("C", "")
    assert normalize_answer_format("(c) 12.8", opts) == ("C", "")
    assert normalize_answer_format("12.8", opts) == ("C", "")          # şık metni -> harf
    assert normalize_answer_format("about 13 percent", opts)[0] is None
    assert normalize_answer_format("Cannot determine from the image", None)[0] is None
    assert normalize_answer_format("The image does not provide information about it.", None)[0] is None
    assert normalize_answer_format("UNKNOWN", None) == ("UNKNOWN", "")  # kısa OCR cevabı reddedilmez
    assert normalize_answer_format("TOM PALMER", None) == ("TOM PALMER", "")


def test_unverifiable_verdict_is_not_shown_as_rejection():
    from agent.planner import Planner
    from common.types import Step, VerifyResult
    unv = VerifyResult(ok=False, reason="unverifiable: the chart facts point to 'X' (option C), not 'D'",
                       evidence={"unverifiable": True}, suggested_answer="C")
    rej = VerifyResult(ok=False, reason="count fits option A", suggested_answer="A")
    steps = [Step(-1, "", "draft", {"answer": "D"}, "", verifier=unv),
             Step(0, "", "answer", {"answer": "D"}, "", verifier=unv),
             Step(1, "", "answer", {"answer": "B"}, "", verifier=rej)]
    h = Planner.__new__(Planner)
    h.max_obs_chars = 800
    text = Planner.format_history(h, steps)
    first, second, third = text.split("\n[")[0], text.split("\n[")[1], text.split("\n[")[2]
    assert "NOT CHECKED" in first and "REJECTED" not in first and "option C" not in first
    assert "NOT CHECKED" in second and "suggested" not in second
    assert "REJECTED - count fits option A" in third and "suggested: 'A'" in third
