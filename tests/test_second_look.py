"""v4: second look (verifiers/second_look.py): bağımsız kontrol "doğrulanamadı" derse aynı VLM'le 2 okuma."""
import json

import numpy as np
import pytest

from common.config import runtime_overrides
from common.types import Item, Verifier, VerifyResult
from tests.mocks import mock_llm
from verifiers.second_look import SecondLookVerifier, canonical

REGION = json.dumps({"found": True, "x1": 100, "y1": 100, "x2": 300, "y2": 300})  # 0-1000: küçük bölge


def _ans(a):
    return json.dumps({"answer": a})


class Base(Verifier):
    category = "counting"

    def __init__(self, result):
        self.result = result

    def verify(self, item, image, candidate, trace):
        return self.result


UNV = VerifyResult(False, "unverifiable: cannot count", evidence={"unverifiable": True})
MC = Item("counting_1", "", "How many cats?", "", "counting", {"options": {"A": "2", "B": "3", "C": "4"}})
OCR = Item("ocr_1", "", "What is the plate number?", "", "ocr")
IMG = np.full((200, 400, 3), 255, np.uint8)


@pytest.fixture(autouse=True)
def _norm_frame():
    with runtime_overrides({"verifiers": {"coord_frame": "norm1000"}}):
        yield


def _verify(tmp_path, responses, item=MC, candidate="B", base=UNV):
    llm, resp = mock_llm(responses, tmp_path)
    v = SecondLookVerifier(Base(base), llm=llm)
    return v.verify(item, IMG, candidate, []), resp


def test_consistent_readings_equal_to_candidate_accept(tmp_path):
    r, resp = _verify(tmp_path, [REGION, _ans("B"), _ans("(b)")])
    assert r.ok and r.evidence["source"] == "second_look"
    assert r.evidence["second_look"]["decision"] == "accept" and "not independent" in r.reason
    # aday cevap okuma istemlerinde yok
    assert len(resp.prompts) == 3 and all("candidate" not in p[1].lower() for p in resp.prompts[1:])
    assert resp.prompts[2][2] == 1  # 2. okuma tek görsel (yakın plan)
    assert r.evidence["second_look"]["closeup"] == "region"


def test_consistent_readings_different_from_candidate_reject_with_suggestion(tmp_path):
    r, _ = _verify(tmp_path, [REGION, _ans("C"), _ans("C")])
    assert not r.ok and not r.evidence.get("unverifiable") and r.suggested_answer == "C"
    assert r.evidence["source"] == "second_look" and r.evidence["independent_reason"] == UNV.reason


def test_inconsistent_readings_stay_unverifiable(tmp_path):
    r, _ = _verify(tmp_path, [REGION, _ans("A"), _ans("C")])
    assert not r.ok and r.evidence["unverifiable"] and r.evidence["second_look"]["decision"] == "inconsistent"
    assert "second look: inconsistent" in r.reason


def test_unusable_reading_stays_unverifiable(tmp_path):
    r, _ = _verify(tmp_path, [REGION, _ans("I cannot see it"), _ans("B")])
    assert r.evidence["unverifiable"]


def test_decisive_independent_result_is_passed_through(tmp_path):
    ok = VerifyResult(True, "counted 3")
    r, resp = _verify(tmp_path, [REGION], base=ok)
    assert r is ok and resp.prompts == []


def test_free_text_reject_suggests_raw_reading(tmp_path):
    r, _ = _verify(tmp_path, [json.dumps({"found": False}), _ans("MH02DN6980"), _ans("mh02dn6980.")], item=OCR,
                   candidate="MH02PN6980")
    assert not r.ok and r.suggested_answer == "MH02DN6980"
    assert r.evidence["second_look"]["closeup"] == "full_clahe"  # bölge yoksa kontrastlı tüm görsel


def test_llm_error_keeps_independent_result(tmp_path):
    r, _ = _verify(tmp_path, ["not json"] * 10)
    assert r.evidence["unverifiable"] and "error" in r.evidence["second_look"]


def test_canonical():
    assert canonical("Answer: c", MC) == "C" and canonical("3", MC) == "B"  # şık metni -> harf
    assert canonical("Z", MC) is None and canonical(None, MC) is None
    assert canonical("Hello.", OCR) == canonical("hello", OCR)


def test_registry_wraps_only_when_enabled():
    from verifiers.registry import get_verifier
    assert type(get_verifier("ocr")).__name__ == "OCRVerifier"
    with runtime_overrides({"verifiers": {"second_look": True}}):
        v = get_verifier("ocr")
        assert isinstance(v, SecondLookVerifier) and v.category == "ocr"
        assert type(v.base).__name__ == "OCRVerifier"


def test_verifier_stats_counts_draft_and_second_look_source(tmp_path, capsys):
    from agent.trace import TraceWriter
    from common.types import Result, Step
    from eval import verifier_stats
    from eval.runs import load_run
    it = Item("counting_1", "", "q", "C", "counting", {"options": {"A": "2", "B": "3", "C": "4"}})
    sl = VerifyResult(False, "second look ...", evidence={"source": "second_look"}, suggested_answer="C")
    steps = [Step(-1, "", "draft", {"answer": "B"}, "", verifier=sl),
             Step(0, "", "answer", {"answer": "C"}, "", verifier=VerifyResult(True, "ok"))]
    TraceWriter("r", tmp_path).write(it, Result(it.id, "C", steps, 3, 0.0, "verified"))
    decs = verifier_stats.collect(load_run(tmp_path / "r"))
    assert [(d["stage"], d["decision"], d["source"]) for d in decs] == [
        ("draft", "reject", "second_look"), ("answer", "accept", "independent")]
    assert decs[0]["suggested_correct"] is True
    assert verifier_stats.main([str(tmp_path / "r"), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "### second_look" in out and "### draft" in out


def test_verifier_check_scripts_split_and_second_look(tmp_path, monkeypatch):
    from experiments.verifier_check import _setup, counting_gold_check
    monkeypatch.setattr(counting_gold_check, "HERE", tmp_path)
    counting_gold_check.main(["--provider", "mock", "--no-llm", "--limit", "1", "--split", "dev", "--second-look",
                              "--tag", "t"])
    out = tmp_path / "counting_gold_check_dev_t_2look.jsonl"
    assert out.exists() and len(out.read_text(encoding="utf-8").splitlines()) == 1
    import argparse
    ap = argparse.ArgumentParser()
    _setup.add_args(ap)
    a = ap.parse_args(["--second-look"])
    assert a.split == "dev"
    with _setup.session(a) as cfg:
        assert cfg["verifiers"]["second_look"] is True
    assert isinstance(_setup.wrap(Base(UNV), a), SecondLookVerifier)
    assert len(_setup.items_for("ocr", "dev")) == 15
