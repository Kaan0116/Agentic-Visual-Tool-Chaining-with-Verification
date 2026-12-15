"""agent/confidence.py: taslak güveni (oy birliği + verifier + second look) ve derin yol ipucu."""
import pytest

from agent.confidence import (deep_hint, estimate, parse_onoff, second_look_decision, verdict_kind,
                              verdict_source, vote_signals)
from common.types import VerifyResult

UNV = VerifyResult(False, "unverifiable: cannot check", evidence={"unverifiable": True})
ACC = VerifyResult(True, "matches OCR")
SL_ACC = VerifyResult(True, "second look ...", evidence={"source": "second_look"})
REJ = VerifyResult(False, "tool counted 5", suggested_answer="5")
SL_REJ = VerifyResult(False, "second look ...", evidence={"source": "second_look"})
ERR = VerifyResult(False, "VERIFIER HATASI: RuntimeError: x")


def test_parse_onoff():
    assert parse_onoff("on") and parse_onoff(True) and parse_onoff("TRUE")
    assert not parse_onoff("off") and not parse_onoff(False) and not parse_onoff(None) and not parse_onoff("")
    with pytest.raises(ValueError):
        parse_onoff("maybe")


def test_verdicts():
    assert [verdict_kind(v) for v in (None, ACC, UNV, REJ, ERR)] == ["none", "accept", "unverifiable", "reject",
                                                                     "error"]
    assert verdict_source(ACC) == "independent" and verdict_source(SL_ACC) == "second_look"
    assert verdict_source(SL_REJ) == "second_look" and verdict_source(UNV) is None
    assert second_look_decision(SL_ACC) == "accept" and second_look_decision(SL_REJ) == "reject"
    wrapped = VerifyResult(False, "x", evidence={"unverifiable": True, "second_look": {"decision": "inconsistent"}})
    assert second_look_decision(wrapped) == "inconsistent" and second_look_decision(UNV) is None


def test_vote_signals():
    assert vote_signals(None, 1.0) == (1, 1, None, None)
    assert vote_signals({"7": 3}, 1.0) == (3, 3, 1.0, True)
    assert vote_signals({"7": 2, "6": 1}, 1.0) == (3, 2, 0.667, False)
    assert vote_signals({"7": 2, "6": 1}, 0.6)[3] is True  # eşik ayarlanabilir
    # kullanılamaz bakış oy birliğini bozar ama aday sayılmaz
    assert vote_signals({"7": 2, "(unusable)": 1}, 1.0) == (3, 2, 0.667, False)
    assert vote_signals({"(unusable)": 2}, 1.0)[1] == 0


def test_levels():
    assert estimate(None, {"7": 3}, None).level == "low"
    assert estimate("7", {"7": 2, "6": 1}, UNV).level == "low"  # bölünmüş oy
    assert estimate("7", {"7": 3}, UNV).level == "medium"  # oy birliği, kontrol yok
    assert estimate("7", None, UNV).level == "medium"  # tek bakış
    assert estimate("7", {"7": 3}, SL_ACC).level == "high"  # oy birliği + aynı-model onayı
    assert estimate("7", None, SL_ACC).level == "medium"  # tek bakışta aynı-model onayı yetmez
    assert estimate("7", {"7": 2, "6": 1}, SL_ACC).level == "low"
    assert estimate("7", {"7": 2, "6": 1}, ACC).level == "high"  # bağımsız onay oy ayrışsa da yeter
    assert estimate("7", {"7": 3}, REJ).level == "low"  # bağımsız ret
    assert estimate("7", {"7": 3}, ERR).level == "medium"  # verifier hatası ret değil
    sl = {"decision": "inconsistent", "readings": [{"raw": "8"}, {"raw": "9"}]}
    c = estimate("7", {"7": 3}, UNV, second_look_info=sl)
    assert c.level == "low" and c.second_look == "inconsistent" and c.second_look_readings == ["8", "9"]
    m = estimate("7", {"7": 2, "6": 1}, UNV).as_meta()
    assert m["level"] == "low" and m["agreement"] == 0.667 and m["candidates"] == {"7": 2, "6": 1}
    assert m["verifier"] == "unverifiable" and m["reasons"]


def test_deep_hint_lists_candidates():
    c = estimate("7", {"7": 2, "6": 1}, UNV)
    h = deep_hint(c, "7", min_tools=2)
    assert "DISAGREE ('7' x2, '6' x1)" in h and "at least 2 tool calls" in h
    c2 = estimate("7", {"7": 3}, UNV, second_look_info={"decision": "reject", "readings": [{"raw": "8"}, {"raw": "8"}]})
    assert "re-readings of the image gave '8', '8'" in deep_hint(c2, "7", min_tools=1)
    assert "tool calls" not in deep_hint(c2, "7", min_tools=1)
    assert "no usable draft" in deep_hint(estimate(None, None, None), None)
    assert "was rejected" in deep_hint(estimate("7", None, REJ), "7")
