"""LLM judge testleri: sahte (mock) LLM, API çağrısı yok."""

from agent.trace import TraceWriter
from common.types import Item, Result, Step
from eval import run_eval
from eval.judge import Judge, is_correct, parse_letters, parse_yes_no
from eval.runs import load_run
from tests.mocks import mock_llm

OPTS = {"A": "3", "B": "6", "C": "4", "D": "5"}


def mcq():
    return Item("counting_10", "", "How many faces?", "C", "counting", {"options": OPTS})


def ocr(gold="ZH105550"):
    return Item("ocr_5", "", "What is the license plate number?", gold, "ocr", {})


def judge(responses, tmp_path):
    llm, resp = mock_llm(responses, tmp_path)
    return Judge(llm=llm, model="mock-vlm", config={"llm": {}}), resp


def test_parsers():
    assert parse_yes_no("Yes.") is True and parse_yes_no(" no") is False and parse_yes_no("maybe") is None
    assert parse_letters("C") == {"C"} and parse_letters("**B**") == {"B"} and parse_letters("A, C") == {"A", "C"}
    assert parse_letters("Z") == {"Z"} and parse_letters("The answer is C") is None


def test_rule_correct_never_calls_llm(tmp_path):
    j, resp = judge(["no"], tmp_path)
    assert j.judge(ocr(), "zh105550")["method"] == "rule"
    assert j.judge(mcq(), "C")["method"] == "rule"
    assert resp.prompts == []


def test_clear_wrong_letter_skips_llm(tmp_path):
    j, resp = judge(["C"], tmp_path)
    r = j.judge(mcq(), "A")
    assert r == {"correct": False, "correct_strict": False, "method": "rule_letter"}
    assert j.judge(mcq(), "5")["method"] == "rule_letter"  # şık metni D'ye eşleşir: kesin yanlış
    assert j.judge(mcq(), "")["method"] == "empty"
    assert resp.prompts == []


def test_mcq_extractor_flips_sentence_answer(tmp_path):
    j, resp = judge(["C"], tmp_path)
    r = j.judge(mcq(), "There are 4 faces.")
    assert r["correct"] and not r["correct_strict"] and r["judge_mode"] == "mcq"
    _sys, prompt, n_images = resp.prompts[0]
    assert n_images == 0 and "C. 4" in prompt and "There are 4 faces." in prompt


def test_mcq_extractor_multiple_or_none_is_wrong(tmp_path):
    assert not judge(["A,C"], tmp_path)[0].judge(mcq(), "3 or 4")["correct"]
    assert not judge(["Z"], tmp_path)[0].judge(mcq(), "I cannot tell")["correct"]


def test_free_form_yes_no(tmp_path):
    j, resp = judge(["yes"], tmp_path)
    r = j.judge(ocr(), "ZH 105550")
    assert r["correct"] and r["judge_mode"] == "free"
    _sys, prompt, _ = resp.prompts[0]
    assert "<ground_truth>ZH105550</ground_truth>" in prompt and "<prediction>ZH 105550</prediction>" in prompt
    j2, _ = judge(["no"], tmp_path)
    assert not j2.judge(ocr(), "ZH105560")["correct"]


def test_list_gold_shows_alternatives(tmp_path):
    j, resp = judge(["yes"], tmp_path)
    it = ocr("['Steamed Pork Dumplinp','xiao long bao']")
    j.judge(it, "soup dumplings")
    assert "any one of: Steamed Pork Dumplinp | xiao long bao" in resp.prompts[0][1]


def test_unparseable_output_retries_once_then_counts_wrong(tmp_path):
    j, resp = judge(["hmm", "still unsure"], tmp_path)
    r = j.judge(ocr(), "ZH 105550")
    assert not r["correct"] and r["judge_failed"] and len(resp.prompts) == 2


def test_store_reuses_decisions_without_llm(tmp_path):
    store = tmp_path / "judge_mock.jsonl"
    j, resp = judge(["yes"], tmp_path)
    assert j.judge(ocr(), "ZH 105550", store)["correct"]
    j2, resp2 = judge(["no"], tmp_path)  # farklı cevap verecek bir LLM: depodan okunmalı
    assert j2.judge(ocr(), "ZH 105550", store)["correct"]
    assert resp2.prompts == [] and len(store.read_text(encoding="utf-8").splitlines()) == 1


def test_is_correct_without_judge_is_rule():
    assert is_correct(ocr(), "zh105550") and not is_correct(ocr(), "ZH 105550")


def test_load_run_and_run_eval_with_judge(tmp_path, monkeypatch):
    w = TraceWriter("r", tmp_path)
    for it, pred in [(ocr(), "ZH 105550"), (mcq(), "C")]:
        w.write(it, Result(it.id, pred, [Step(0, "", "answer", {"answer": pred}, "")], 1, 0.0, "planner_stop"))
    j, _ = judge(["yes"], tmp_path)
    recs = {r["item_id"]: r for r in load_run(tmp_path / "r", judge=j)}
    assert recs["ocr_5"]["correct"] and not recs["ocr_5"]["correct_strict"]
    assert recs["counting_10"]["correct"] and recs["counting_10"]["correct_strict"]
    assert (tmp_path / "r" / "judge_mock-vlm.jsonl").exists()
    # CLI: depodaki kararla, LLM çağırmadan
    monkeypatch.setattr("eval.run_eval.judge_from_args", lambda args: judge(["no"], tmp_path)[0])
    assert run_eval.main([str(tmp_path / "r"), "--judge"]) == 0
    flips = (tmp_path / "r" / "judge_flips.csv").read_text(encoding="utf-8")
    assert "ocr_5" in flips and "counting_10" not in flips
    rows = (tmp_path / "r" / "metrics.csv").read_text(encoding="utf-8")
    assert "accuracy_strict" in rows
