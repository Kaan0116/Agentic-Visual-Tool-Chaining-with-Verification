"""v4: değişiklik kapısı politikaları (strict / veto / free), verify_draft_stop, CLI bayrakları ve ablation kolları."""
import argparse
import json

import pytest

from agent.executor import ToolExecutor
from agent.loop import Agent, apply_gate, normalize_policy
from agent.run import cli_overrides
from agent.trace import TraceWriter
from common.types import Item, Result, Step, Verifier, VerifyResult
from eval import ablation
from eval.metrics import final_from_rows, format_gate, gate_counterfactual
from eval.runs import load_run
from tests.mocks import MockCountTool, MockCropTool, make_item, mock_llm

DRAFT = json.dumps({"thought": "looks like seven", "answer": "7"})
CALL_COUNT = {"thought": "count blobs", "action": "call_tool", "tool": "count_blobs", "params": {"threshold": 128}}


def _agent(tmp_path, responses, verifier, **cfg):
    llm, resp = mock_llm(responses, tmp_path)
    config = {"agent": {"runs_dir": str(tmp_path / "runs"), "max_steps": 6, "draft_first": True, **cfg}}
    ex = ToolExecutor([MockCountTool(7), MockCropTool()])
    return Agent(llm=llm, executor=ex, verifier_lookup=lambda c: verifier, config=config, run_id="g"), resp


class Scripted(Verifier):
    """cevap -> 'ok' | 'reject' | 'unv' (varsayılan unv); çağrıları sayar."""
    category = "counting"

    def __init__(self, table):
        self.table = table
        self.calls = []

    def verify(self, item, image, candidate, trace):
        self.calls.append(candidate)
        kind = self.table.get(candidate, "unv")
        if kind == "ok":
            return VerifyResult(True, "ok")
        if kind == "reject":
            return VerifyResult(False, "wrong", suggested_answer="7")
        return VerifyResult(False, "unverifiable: cannot check", evidence={"unverifiable": True})


# ---------------------------------------------------------------- saf kurallar
def test_normalize_policy():
    assert normalize_policy("verifier") == "strict" and normalize_policy(None) == "strict"
    assert normalize_policy("VETO") == "veto"
    with pytest.raises(ValueError):
        normalize_policy("lenient")


@pytest.mark.parametrize("policy,cand,accepted,rejected,expected", [
    ("strict", "9", set(), set(), True),          # onaysız değişiklik geri alınır
    ("strict", "9", {"9"}, set(), False),         # onaylı değişiklik geçer
    ("strict", "9", set(), {"7"}, False),         # taslak reddedildiyse değişiklik serbest
    ("veto", "9", set(), set(), False),           # doğrulanamayan değişiklik geçer
    ("veto", "9", set(), {"9"}, True),            # açıkça reddedilen değişiklik geri alınır
    ("veto", "9", {"7"}, set(), True),            # taslak onaylıydı, yeni cevap onaysız
    ("veto", "9", set(), {"9", "7"}, False),      # taslak da reddedildi
    ("free", "9", set(), {"9"}, False),
    ("strict", "7", set(), set(), False),         # aynı cevap: kapı konusu değil
])
def test_apply_gate(policy, cand, accepted, rejected, expected):
    assert apply_gate(policy, cand, "7", accepted, rejected) is expected


# ---------------------------------------------------------------- döngü
def test_veto_lets_unverifiable_change_through(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], Scripted({}),
                      change_policy="veto", min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert r.final_answer == "9" and r.meta["final_from"] == "planner" and r.stopped_by == "unverifiable"
    assert r.meta["planner_final"] == "9" and r.meta["change_policy"] == "veto"


def test_strict_reverts_same_run(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], Scripted({}),
                      change_policy="strict", min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert r.final_answer == "7" and r.meta["final_from"] == "kept_draft" and r.stopped_by == "kept_draft"
    assert r.meta["planner_final"] == "9"


def test_legacy_policy_name_is_strict(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT], Scripted({}), change_policy="verifier")
    assert agent.change_policy == "strict"


def test_veto_reverts_explicitly_rejected_change(tmp_path):
    v = Scripted({"9": "reject"})
    agent, _ = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], v,
                      change_policy="veto", min_tool_calls=1)
    r = agent.run(make_item(tmp_path), max_steps=2)
    assert v.calls == ["7", "9"]
    assert r.final_answer == "7" and r.meta["final_from"] == "kept_draft" and r.meta["planner_final"] == "9"


def test_free_keeps_planner_answer_even_if_rejected(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], Scripted({"9": "reject"}),
                      change_policy="free", min_tool_calls=1)
    r = agent.run(make_item(tmp_path), max_steps=2)
    assert r.final_answer == "9" and r.meta["final_from"] == "planner" and r.stopped_by == "max_steps"


def test_verify_draft_stop_false_still_checks_with_tools(tmp_path):
    v = Scripted({"7": "ok"})
    agent, resp = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"}], v,
                         verify_draft_stop=False, min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert [s.tool for s in r.steps] == ["draft", "count_blobs", "answer"]
    assert r.stopped_by == "verified" and r.final_answer == "7" and r.meta["final_from"] == "draft"
    assert v.calls == ["7"]  # onaylı cevap yeniden doğrulanmadı
    assert "ACCEPTED by the verifier" in resp.prompts[1][1]
    assert r.meta["n_tool_calls"] == 1 and r.meta["verify_draft_stop"] is False


def test_verify_draft_stop_false_change_from_accepted_draft_is_reverted(tmp_path):
    for policy in ("strict", "veto"):
        v = Scripted({"7": "ok"})
        agent, _ = _agent(tmp_path / policy, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], v,
                          verify_draft_stop=False, min_tool_calls=1, change_policy=policy)
        r = agent.run(make_item(tmp_path / policy))
        assert r.final_answer == "7" and r.meta["final_from"] == "kept_draft", policy


def test_verify_draft_stop_true_is_v3_behaviour(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT], Scripted({"7": "ok"}))
    r = agent.run(make_item(tmp_path))
    assert [s.tool for s in r.steps] == ["draft"] and r.stopped_by == "verified" and r.n_calls == 1


def test_no_draft_mode(tmp_path):
    agent, _ = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "9"}], Scripted({}), draft_first=False,
                      change_policy="strict")
    r = agent.run(make_item(tmp_path))
    assert r.final_answer == "9" and r.meta["draft"] is None and r.meta["final_from"] == "planner"


# ---------------------------------------------------------------- CLI
def _ns(**kw):
    base = dict(provider=None, model=None, change_policy=None, no_draft=False, no_verify_draft_stop=False,
                second_look=False)
    return argparse.Namespace(**{**base, **kw})


def test_cli_overrides():
    assert cli_overrides(_ns()) == {}
    o = cli_overrides(_ns(provider="mock", change_policy="veto", no_draft=True, no_verify_draft_stop=True,
                          second_look=True))
    assert o["llm"] == {"provider": "mock"}
    assert o["agent"] == {"change_policy": "veto", "draft_first": False, "verify_draft_stop": False}
    assert o["verifiers"] == {"second_look": True}


# ---------------------------------------------------------------- metrikler ve ablation
def _rec(writer, item, final, draft, planner_final, final_from, stopped="kept_draft"):
    writer.write(item, Result(item.id, final, [Step(0, "", "answer", {"answer": final}, "")], 1, 0.0, stopped,
                              meta={"draft": draft, "planner_final": planner_final, "final_from": final_from}))


def _items():
    opts = {"A": "1", "B": "2", "C": "3"}
    return [Item(f"counting_{i}", "", "q?", g, "counting", {"options": opts}) for i, g in enumerate("ABCAB")]


def test_final_from_rows_and_gate_counterfactual(tmp_path):
    it = _items()
    w = TraceWriter("strict", tmp_path)
    _rec(w, it[0], "A", "A", "B", "kept_draft")    # taslak doğru, planner yanlış
    _rec(w, it[1], "A", "A", "B", "kept_draft")    # planner doğruydu
    _rec(w, it[2], "A", "A", "B", "kept_draft")    # ikisi de yanlış
    _rec(w, it[3], "A", "A", "A", "draft", "verified")
    _rec(w, it[4], "B", "A", "B", "planner", "unverifiable")
    recs = load_run(tmp_path / "strict")
    rows = {r["final_from"]: r for r in final_from_rows(recs)}
    assert rows["kept_draft"]["n"] == 3 and rows["kept_draft"]["correct"] == 1
    assert rows["draft"]["accuracy"] == 1.0 and rows["planner"]["correct"] == 1
    cf = gate_counterfactual(recs)
    assert cf == {"n": 3, "draft_right": 1, "planner_right": 1, "both_wrong": 1, "both_right": 0, "net_gain": 0}
    assert "net +0" in format_gate(cf)


def test_ablation_run_names_and_arms():
    names = ablation.run_names("v4", "dev", [6], ["baseline", "agent_free", "agent_verif_veto"])
    assert names == {"baseline": "v4_dev_baseline", "agent_free_n6": "v4_dev_agent_free_n6",
                     "agent_verif_veto_n6": "v4_dev_agent_verif_veto_n6"}
    assert "--no-verifier" in ablation.ARMS["agent_free"]
    assert "--second-look" in ablation.ARMS["agent_verif2_strict"]
    assert ablation._split_label("agent_verif_strict_n6") == ("agent_verif_strict", "6")


def test_ablation_cmd_run_passes_arm_flags(monkeypatch):
    calls = []
    monkeypatch.setattr("agent.run.main", lambda argv: calls.append(("agent", argv)) or 0)
    monkeypatch.setattr("baseline.run_baseline.main", lambda argv: calls.append(("baseline", argv)) or 0)
    monkeypatch.setattr("eval.cost_report.main", lambda argv: 0)
    rc = ablation.main(["run", "--split", "dev", "--tag", "t", "--steps", "2", "--limit", "1", "--provider", "mock",
                        "--arms", "baseline", "agent_free", "agent_verif_veto"])
    assert rc == 0
    kinds = [c[0] for c in calls]
    assert kinds == ["baseline", "agent", "agent"]
    free, veto = calls[1][1], calls[2][1]
    assert "--no-verifier" in free and free[free.index("--run-id") + 1] == "t_dev_agent_free_n2"
    assert veto[veto.index("--change-policy") + 1] == "veto" and "--no-verifier" not in veto
    assert ablation.main(["run", "--split", "dev", "--tag", "t", "--provider", "mock", "--arms", "nope"]) == 2


def test_ablation_table_contrasts_and_gate(tmp_path):
    it = _items()
    base = TraceWriter("t_dev_baseline", tmp_path)
    free = TraceWriter("t_dev_agent_verif_free_n6", tmp_path)
    strict = TraceWriter("t_dev_agent_verif_strict_n6", tmp_path)
    for i, x in enumerate(it):
        base.write(x, Result(x.id, "A", [], 1, 0.0, "single_shot"))
        _rec(free, x, "B", "A", "B", "planner", "unverifiable")
        if x.answer == "A":
            _rec(strict, x, "A", "A", "B", "kept_draft")
        else:
            _rec(strict, x, "B", "A", "B", "planner", "verified")
    runs = {"baseline": tmp_path / "t_dev_baseline", "agent_verif_free_n6": tmp_path / "t_dev_agent_verif_free_n6",
            "agent_verif_strict_n6": tmp_path / "t_dev_agent_verif_strict_n6"}
    rows, contrib, n = ablation.build_table(runs)
    by = {r["config"]: r for r in rows}
    assert n == 5 and by["agent_verif_strict_n6"]["accuracy"] == 0.8
    assert not (by["baseline"]["p_vs_baseline"] == by["baseline"]["p_vs_baseline"])  # nan
    assert "kept_draft:2" in by["agent_verif_strict_n6"]["final_from"]
    c = [r for r in contrib if r["category"] == "all"]
    assert [r["what"] for r in c] == ["strict kapı"]
    assert c[0]["only_other_correct"] == 2  # kapı 2 soruyu kurtardı
    gl = ablation.gate_lines(runs, set(x.id for x in it))
    assert len(gl) == 1 and "taslak doğru/planner yanlış 2" in gl[0]
    assert ablation.main(["table", "--runs", *[f"{k}={v}" for k, v in runs.items()], "--no-write"]) == 0
