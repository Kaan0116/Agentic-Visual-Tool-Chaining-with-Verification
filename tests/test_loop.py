"""Mock araç + mock verifier + senaryolu LLM ile uçtan uca loop testleri."""
import json

from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.trace import load_trace
from tests.mocks import MockCountTool, MockCountVerifier, MockCropTool, make_item, mock_llm


def _agent(tmp_path, responses, verifier=None, tools=None, **cfg):
    llm, resp = mock_llm(responses, tmp_path)
    config = {"agent": {"runs_dir": str(tmp_path / "runs"), "max_steps": 6, **cfg}}
    ex = ToolExecutor(tools if tools is not None else [MockCountTool(7), MockCropTool()])
    agent = Agent(llm=llm, executor=ex, verifier_lookup=lambda c: verifier, config=config, run_id="test")
    return agent, resp


CALL_COUNT = {"thought": "count blobs", "action": "call_tool", "tool": "count_blobs", "params": {"threshold": 128}}
CROP = {"thought": "zoom", "action": "call_tool", "tool": "crop", "params": {"x": 0, "y": 0, "w": 30, "h": 30}}


def test_verifier_rejects_then_accepts(tmp_path):
    v = MockCountVerifier()
    agent, resp = _agent(tmp_path, [CROP, CALL_COUNT,
                                    {"thought": "guess", "action": "answer", "answer": "6"},
                                    {"thought": "use suggestion", "action": "answer", "answer": "7"}], v)
    item = make_item(tmp_path)
    r = agent.run(item)
    assert r.stopped_by == "verified" and r.final_answer == "7"
    assert [s.tool for s in r.steps] == ["crop", "count_blobs", "answer", "answer"]
    assert r.steps[2].verifier.ok is False and r.steps[3].verifier.ok is True
    assert r.n_calls == 4 and r.cost_usd > 0
    # crop görseli çalışma görseli oldu -> sonraki planner çağrıları 2 görsel aldı
    assert [p[2] for p in resp.prompts] == [1, 2, 2, 2]
    # verifier geri bildirimi planner'a ulaştı
    assert "REJECTED" in resp.prompts[3][1] and "'7'" in resp.prompts[3][1]
    # gold cevap planner'a ve verifier'a sızmadı
    assert all(it.answer == "" for it in v.seen_items)
    # trace dosyası yazıldı ve geri okunabiliyor
    path = tmp_path / "runs" / "test" / "t_1.json"
    it2, r2 = load_trace(path)
    assert it2.answer == "7" and r2.final_answer == "7" and r2.steps[3].verifier.ok
    assert (tmp_path / "runs" / "test" / r.steps[0].image_path).exists()
    summary = json.loads((tmp_path / "runs" / "test" / "summary.jsonl").read_text(encoding="utf-8"))
    assert summary["stopped_by"] == "verified"


def test_no_verifier_mode_stops_at_first_answer(tmp_path):
    agent, _ = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "6"}], MockCountVerifier())
    r = agent.run(make_item(tmp_path), use_verifier=False)
    assert r.stopped_by == "planner_stop" and r.final_answer == "6" and r.steps[-1].verifier is None


def test_max_steps_returns_last_candidate(tmp_path):
    v = MockCountVerifier()
    agent, resp = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "5"},
                                    {"action": "answer", "answer": "4"}], v)
    r = agent.run(make_item(tmp_path), max_steps=3)
    assert r.stopped_by == "max_steps" and r.final_answer == "4" and len(r.steps) == 3
    assert "LAST step" in resp.prompts[-1][1]


def test_repeated_call_is_blocked(tmp_path):
    tool = MockCountTool(7)
    agent, resp = _agent(tmp_path, [CALL_COUNT, CALL_COUNT, CALL_COUNT, {"action": "answer", "answer": "7"}],
                         MockCountVerifier(), tools=[tool])
    r = agent.run(make_item(tmp_path))
    assert tool.calls == 1
    assert [s.error for s in r.steps[:3]] == [None, "repeat", "repeat"]
    assert "repeating identical tool calls" in resp.prompts[3][1]
    assert r.stopped_by == "verified"


def test_same_call_on_new_working_image_is_allowed(tmp_path):
    tool = MockCountTool(7)
    agent, _ = _agent(tmp_path, [CALL_COUNT, CROP, CALL_COUNT, {"action": "answer", "answer": "7"}],
                      None, tools=[tool, MockCropTool()])
    r = agent.run(make_item(tmp_path))
    assert tool.calls == 2 and r.stopped_by == "planner_stop"


def test_invalid_planner_output_counts_as_failed_step(tmp_path):
    agent, resp = _agent(tmp_path, ["garbage"] * 6 + [json.dumps({"action": "answer", "answer": "7"})], None)
    r = agent.run(make_item(tmp_path), max_steps=3)
    # adım 1: 3 JSON denemesi x 2 planner denemesi = 6 çağrı, hepsi bozuk -> invalid
    assert r.steps[0].tool == "invalid" and r.steps[0].error == "invalid"
    assert r.steps[1].tool == "answer" and r.final_answer == "7"
    assert r.n_calls == 7


def test_tool_error_is_observation(tmp_path):
    from tests.mocks import FailingTool
    agent, resp = _agent(tmp_path, [{"action": "call_tool", "tool": "explode", "params": {}},
                                    {"action": "answer", "answer": "1"}], None, tools=[FailingTool()])
    r = agent.run(make_item(tmp_path))
    assert r.steps[0].error == "tool_error" and "HATA" in r.steps[0].observation_text
    assert "boom" in resp.prompts[1][1]


def test_verifier_crash_does_not_hang(tmp_path):
    class Crash(MockCountVerifier):
        def verify(self, *a):
            raise RuntimeError("x")

    agent, _ = _agent(tmp_path, [{"action": "answer", "answer": "3"}], Crash())
    r = agent.run(make_item(tmp_path))
    assert r.stopped_by == "planner_stop" and r.steps[0].error == "verifier_error"


def test_rejected_answer_not_reverified(tmp_path):
    v = MockCountVerifier()
    agent, _ = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "5"},
                                 {"action": "answer", "answer": "5"}, {"action": "answer", "answer": "7"}], v)
    r = agent.run(make_item(tmp_path))
    assert len(v.seen_items) == 2 and r.steps[2].error == "repeat_answer" and r.stopped_by == "verified"


class _UnverifiableVerifier:
    """Desteklenmeyen grafik türü gibi: her zaman 'doğrulanamadı' der."""
    category = "chart"

    def __init__(self):
        self.calls = 0

    def verify(self, item, image, candidate, trace):
        from verifiers.base import unverifiable
        self.calls += 1
        return unverifiable("pie charts are not supported", chart_type="pie")


def test_unverifiable_accepts_answer_without_rejecting(tmp_path):
    v = _UnverifiableVerifier()
    agent, resp = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "B"},
                                    {"action": "answer", "answer": "C"}], v)
    r = agent.run(make_item(tmp_path, category="chart"))
    assert r.stopped_by == "unverifiable" and r.final_answer == "B"
    assert v.calls == 1 and len(r.steps) == 2
    assert r.steps[-1].verifier.evidence["unverifiable"] is True
    assert not any("REJECTED" in p[1] for p in resp.prompts)  # planner'a ret geri bildirimi gitmedi


def test_min_tool_calls_rejects_toolless_answer(tmp_path):
    agent, resp = _agent(tmp_path, [{"action": "answer", "answer": "7"}, CALL_COUNT,
                                    {"action": "answer", "answer": "7"}], MockCountVerifier(), min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert r.steps[0].error == "premature_answer" and r.steps[0].verifier is None
    assert "without using any tool" in resp.prompts[1][1]
    assert r.stopped_by == "verified" and r.final_answer == "7"
    assert r.meta["min_tool_calls"] == 1


def test_min_tool_calls_not_enforced_on_last_step(tmp_path):
    agent, _ = _agent(tmp_path, [{"action": "answer", "answer": "5"}, {"action": "answer", "answer": "6"}],
                      None, min_tool_calls=1)
    r = agent.run(make_item(tmp_path), max_steps=2)
    assert r.steps[0].error == "premature_answer" and r.final_answer == "6"


def test_step_budget_hidden_until_last_step(tmp_path):
    # Ara adımlarda N görünmez -> farklı max_steps'li koşuların prompt'ları aynı (önbellek paylaşımı)
    a1, r1 = _agent(tmp_path / "a", [CALL_COUNT, {"action": "answer", "answer": "7"}], None)
    a2, r2 = _agent(tmp_path / "b", [CALL_COUNT, {"action": "answer", "answer": "7"}], None)
    a1.run(make_item(tmp_path / "a"), max_steps=4)
    a2.run(make_item(tmp_path / "b"), max_steps=8)
    assert "Step 1." in r1.prompts[0][1] and " of " not in r1.prompts[0][1].split("Step 1")[1][:5]
    assert r1.prompts[0][1] == r2.prompts[0][1]
    a3, r3 = _agent(tmp_path / "c", [{"action": "answer", "answer": "7"}], None)
    a3.run(make_item(tmp_path / "c"), max_steps=1)
    assert "Step 1 of 1." in r3.prompts[0][1]


def test_box_in_original_frame_runs_on_original_image(tmp_path):
    # crop sonrası çalışma görseli 30x30; planner orijinal (80x60) koordinatla bölge istiyor -> orijinalde çalışır
    from common.types import Observation, Tool

    class BoxTool(Tool):
        name = "boxer"
        description = "x"
        params_schema = {"type": "object", "properties": {k: {"type": "number"} for k in ("x1", "y1", "x2", "y2")}}

        def __init__(self):
            self.shapes = []

        def run(self, image, x1, y1, x2, y2):
            self.shapes.append(image.shape[:2])
            return Observation(text="ok")

    tool = BoxTool()
    call = {"action": "call_tool", "tool": "boxer", "params": {"x1": 40, "y1": 20, "x2": 75, "y2": 55}}
    agent, resp = _agent(tmp_path, [CROP, call, {"action": "answer", "answer": "7"}], None,
                         tools=[tool, MockCropTool()])
    r = agent.run(make_item(tmp_path))
    assert tool.shapes == [(60, 80)]  # orijinal görsel
    assert r.steps[1].params.get("source") == "original" and r.steps[1].data.get("_auto_original")
    assert "ORIGINAL image" in r.steps[1].observation_text
    # kutu çalışma görseline sığıyorsa dokunulmaz
    tool2 = BoxTool()
    small = {"action": "call_tool", "tool": "boxer", "params": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}}
    agent2, _ = _agent(tmp_path / "b", [CROP, small, {"action": "answer", "answer": "7"}], None,
                       tools=[tool2, MockCropTool()])
    agent2.run(make_item(tmp_path / "b"))
    assert tool2.shapes == [(30, 30)]


# ---------------------------------------------------------------- v3: önce bak, sonra doğrula
DRAFT = json.dumps({"thought": "looks like seven", "answer": "7"})


class _AcceptSeven:
    category = "counting"

    def verify(self, item, image, candidate, trace):
        from common.types import VerifyResult
        return VerifyResult(ok=candidate == "7", reason="checked")


def test_draft_verified_immediately_stops(tmp_path):
    agent, resp = _agent(tmp_path, [DRAFT], _AcceptSeven(), draft_first=True)
    r = agent.run(make_item(tmp_path))
    assert r.steps[0].tool == "draft" and r.steps[0].verifier.ok
    assert r.stopped_by == "verified" and r.final_answer == "7" and r.n_calls == 1
    assert r.meta["final_from"] == "draft"


def test_unsupported_change_from_draft_is_reverted(tmp_path):
    # Verifier hiçbir şeyi doğrulayamıyor -> planner'ın farklı cevabı kapıdan geçmez, taslak korunur
    from common.types import Verifier, VerifyResult

    class Unv(Verifier):
        category = "counting"

        def verify(self, item, image, candidate, trace):
            return VerifyResult(ok=False, reason="cannot check", evidence={"unverifiable": True})

    agent, resp = _agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], Unv(),
                         draft_first=True, min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert [s.tool for s in r.steps] == ["draft", "count_blobs", "answer"]
    assert r.final_answer == "7" and r.stopped_by == "kept_draft" and r.meta["final_from"] == "kept_draft"
    assert "DRAFT ANSWER" in resp.prompts[1][1] and "CHECK it" in resp.prompts[1][1]
    # verifier'sız (ablation) kapı yok: planner'ın cevabı geçer
    agent2, _ = _agent(tmp_path / "b", [DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}], Unv(),
                       draft_first=True)
    r2 = agent2.run(make_item(tmp_path / "b"), use_verifier=False)
    assert r2.final_answer == "9" and r2.stopped_by == "planner_stop"


def test_rejected_draft_allows_change_and_empty_run_falls_back_to_draft(tmp_path):
    # MockCountVerifier: 7 doğru. Taslak 6 reddedilir -> planner 7 der -> onay
    bad = json.dumps({"thought": "", "answer": "6"})
    agent, _ = _agent(tmp_path, [bad, CALL_COUNT, {"action": "answer", "answer": "7"}], MockCountVerifier(),
                      draft_first=True)
    r = agent.run(make_item(tmp_path))
    assert r.steps[0].verifier.ok is False and r.final_answer == "7" and r.stopped_by == "verified"
    # planner hiç geçerli cevap üretemezse taslak kullanılır
    agent2, _ = _agent(tmp_path / "c", [DRAFT] + ["garbage"] * 12, None, draft_first=True)
    r2 = agent2.run(make_item(tmp_path / "c"), max_steps=2)
    assert r2.final_answer == "7" and r2.meta["final_from"] in ("draft", "draft_fallback")


def test_draft_samples_majority_vote_and_votes_shown(tmp_path):
    """draft_samples=3: çoğunluk cevabı taslak olur; ayrışan oylar planner'a gösterilir."""
    six = json.dumps({"thought": "six", "answer": "6"})
    agent, resp = _agent(tmp_path, [six, DRAFT, DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"}], None,
                         draft_first=True, draft_samples=3)
    agent._sample_llms = {1: agent.llm, 2: agent.llm}  # mock: aynı sıralı cevaplayıcı
    r = agent.run(make_item(tmp_path))
    d = r.steps[0]
    assert d.tool == "draft" and d.params["answer"] == "7" and d.params["votes"] == {"6": 1, "7": 2}
    assert r.meta["draft"] == "7" and r.n_calls == 5
    assert "independent direct looks DISAGREE: '7' x2, '6' x1" in resp.prompts[3][1]


def test_draft_samples_use_separate_cache_salts(tmp_path):
    agent, _ = _agent(tmp_path, [DRAFT], None, draft_first=True, draft_samples=2)
    agent.config = {**agent.config, "llm": {"provider": "mock", "model": "mock", "cache_salt": "r2"}}
    s1 = agent._sample_llm(1)
    assert agent._sample_llm(0) is agent.llm and s1.cfg["cache_salt"] == "r2draft1" and agent._sample_llm(1) is s1


def test_gold_and_reference_toolchain_hidden_from_verifier(tmp_path):
    seen = {}

    class Spy:
        category = "counting"

        def verify(self, item, image, candidate, trace):
            from common.types import VerifyResult
            seen["answer"], seen["meta"] = item.answer, dict(item.meta)
            return VerifyResult(ok=True, reason="ok")

    agent, _ = _agent(tmp_path, [CALL_COUNT, {"action": "answer", "answer": "7"}], Spy())
    it = make_item(tmp_path)
    it.meta["gt_toolchain"] = ["Crop", "Flip"]
    agent.run(it)
    assert seen["answer"] == "" and "gt_toolchain" not in seen["meta"]


# ---------------------------------------------------------------- çabanın belirsizliğe göre yönlendirilmesi
SIX = json.dumps({"thought": "six", "answer": "6"})


class _Unv:
    category = "counting"

    def __init__(self):
        self.calls = 0

    def verify(self, item, image, candidate, trace):
        from common.types import VerifyResult
        self.calls += 1
        return VerifyResult(ok=False, reason="cannot check", evidence={"unverifiable": True})


def _routing_agent(tmp_path, responses, verifier, samples=3, **cfg):
    agent, resp = _agent(tmp_path, responses, verifier, draft_first=True, draft_samples=samples,
                         change_policy="free", min_tool_calls=1, **cfg)
    agent._sample_llms = {1: agent.llm, 2: agent.llm}  # mock: aynı sıralı cevaplayıcı
    return agent, resp


def _fake_second_look(decision, readings=("7", "7")):
    from common.types import VerifyResult
    calls = []

    def fn(hidden, original, draft, vr):
        calls.append(draft)
        info = {"decision": decision, "readings": [{"raw": r, "canonical": r} for r in readings]}
        if decision == "accept":
            return VerifyResult(ok=True, reason="second look agrees", evidence={"source": "second_look"}), info
        return vr, info
    return fn, calls


def test_routing_off_records_confidence_only(tmp_path):
    agent, resp = _routing_agent(tmp_path, [SIX, DRAFT, DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"}],
                                 _Unv())
    r = agent.run(make_item(tmp_path))
    assert r.meta["confidence"]["level"] == "low" and r.meta["confidence"]["candidates"] == {"6": 1, "7": 2}
    assert r.meta["effort"] is None and r.meta["max_steps"] == 6
    assert not any("UNCERTAIN" in p[1] for p in resp.prompts)
    # taslaksız koşuda güven yok
    agent2, _ = _agent(tmp_path / "b", [CALL_COUNT, {"action": "answer", "answer": "7"}], None)
    assert agent2.run(make_item(tmp_path / "b")).meta["confidence"] is None


def test_routing_split_votes_go_deep(tmp_path):
    """Bölünmüş oylar -> derin yol: daha çok adım, en az 2 araç, adayları sayan ipucu; second look çağrılmaz."""
    agent, resp = _routing_agent(tmp_path, [SIX, DRAFT, DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"},
                                            CROP, {"action": "answer", "answer": "7"}], _Unv(),
                                 effort_routing="on")
    agent._second_look_draft, sl_calls = _fake_second_look("accept")
    r = agent.run(make_item(tmp_path))
    assert sl_calls == []
    assert r.meta["effort"] == {"route": "deep", "max_steps": 8, "min_tool_calls": 2, "planner_model": "mock-vlm",
                                "second_look": None}
    assert r.meta["max_steps"] == 6 and r.meta["min_tool_calls"] == 1  # yapılandırılan değerler aynen
    assert "UNCERTAIN question: the 3 independent direct looks DISAGREE ('7' x2, '6' x1)" in resp.prompts[3][1]
    # tek araçtan sonraki cevap erken sayıldı (derin yolda asgari 2 araç)
    assert [s.tool for s in r.steps] == ["draft", "count_blobs", "answer", "crop", "answer"]
    assert r.steps[2].error == "premature_answer" and r.final_answer == "7"


def test_routing_agreed_draft_second_look_accept_stops(tmp_path):
    agent, resp = _routing_agent(tmp_path, [DRAFT, DRAFT, DRAFT, CALL_COUNT], _Unv(), effort_routing="on")
    agent._second_look_draft, sl_calls = _fake_second_look("accept")
    r = agent.run(make_item(tmp_path))
    assert sl_calls == ["7"] and r.stopped_by == "verified" and r.final_answer == "7"
    assert len(resp.prompts) == 3  # yalnız 3 taslak bakışı; planner yok
    assert r.meta["confidence"]["level"] == "high" and r.meta["effort"]["route"] == "stop"
    assert r.meta["effort"]["second_look"] == "accept" and r.steps[0].data["second_look"]["decision"] == "accept"
    assert r.steps[0].verifier.ok


def test_routing_agreed_draft_second_look_disagrees_goes_deep(tmp_path):
    agent, resp = _routing_agent(tmp_path, [DRAFT, DRAFT, DRAFT, CALL_COUNT, CROP,
                                            {"action": "answer", "answer": "8"}], _Unv(), effort_routing="on")
    agent._second_look_draft, _ = _fake_second_look("reject", readings=("8", "8"))
    r = agent.run(make_item(tmp_path))
    assert r.meta["confidence"]["level"] == "low" and r.meta["effort"]["route"] == "deep"
    # aynı modelin reti bağımsız ret sayılmaz: taslak 'rejected' olmaz, planner'a REJECTED gösterilmez
    assert not r.steps[0].verifier.ok and r.steps[0].verifier.evidence.get("unverifiable")
    assert "re-readings of the image gave '8', '8'" in resp.prompts[3][1] and "REJECTED" not in resp.prompts[3][1]
    assert r.final_answer == "8"


def test_routing_agreed_unchecked_draft_takes_normal_loop(tmp_path):
    agent, resp = _routing_agent(tmp_path, [DRAFT, DRAFT, DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"}],
                                 _Unv(), effort_routing="on", routing_second_look=False)
    r = agent.run(make_item(tmp_path))
    assert r.meta["confidence"]["level"] == "medium"
    assert r.meta["effort"]["route"] == "normal" and r.meta["effort"]["max_steps"] == 6
    assert not any("UNCERTAIN" in p[1] for p in resp.prompts)


def test_routing_same_model_accept_without_votes_does_not_stop(tmp_path):
    """Tek bakış + second look onayı: oy birliği bilinmiyor -> erken durma yok, planner araçla kontrol eder."""
    agent, resp = _routing_agent(tmp_path, [DRAFT, CALL_COUNT, {"action": "answer", "answer": "7"}], _Unv(),
                                 samples=1, effort_routing="on")
    agent._second_look_draft, _ = _fake_second_look("accept")
    r = agent.run(make_item(tmp_path))
    assert r.meta["confidence"]["level"] == "medium" and r.meta["effort"]["route"] == "normal"
    assert "accepted only by a re-reading with the same model" in resp.prompts[1][1]
    assert [s.tool for s in r.steps] == ["draft", "count_blobs", "answer"] and r.stopped_by == "verified"


def test_routing_independent_accept_stops_even_with_split_votes(tmp_path):
    agent, resp = _routing_agent(tmp_path, [SIX, DRAFT, DRAFT], _AcceptSeven(), effort_routing="on")
    agent._second_look_draft, sl_calls = _fake_second_look("accept")
    r = agent.run(make_item(tmp_path))
    assert sl_calls == [] and r.stopped_by == "verified" and len(resp.prompts) == 3
    assert r.meta["confidence"]["level"] == "high" and r.meta["confidence"]["verifier_source"] == "independent"


def test_routing_rejected_draft_goes_deep(tmp_path):
    agent, resp = _routing_agent(tmp_path, [SIX, SIX, SIX, CALL_COUNT, CROP, {"action": "answer", "answer": "7"}],
                                 MockCountVerifier(), effort_routing="on")
    r = agent.run(make_item(tmp_path))
    assert r.meta["confidence"]["level"] == "low" and r.meta["effort"]["route"] == "deep"
    assert "the draft '6' was rejected" in resp.prompts[3][1] and r.final_answer == "7"


def test_routing_escalation_model_used_only_on_deep_route(tmp_path):
    from agent.planner import Planner
    agent, resp = _routing_agent(tmp_path, [SIX, DRAFT, DRAFT], _Unv(), effort_routing="on",
                                 escalation_model="big-vlm")
    esc_llm, esc_resp = mock_llm([CALL_COUNT, CROP, {"action": "answer", "answer": "7"}], tmp_path)
    agent._escalation_planner = Planner(esc_llm)
    r = agent.run(make_item(tmp_path))
    assert len(resp.prompts) == 3 and len(esc_resp.prompts) == 3  # taslaklar ana modelde, planner güçlüde
    assert r.meta["effort"]["route"] == "deep" and r.meta["effort"]["planner_model"] == "mock-vlm"
    assert r.final_answer == "7" and r.n_calls == 6  # kullanım sayacı iki LLM'i de sayar
    # güvenli (normal) yolda ana planner
    agent2, resp2 = _routing_agent(tmp_path / "b", [DRAFT, DRAFT, DRAFT, CALL_COUNT,
                                                    {"action": "answer", "answer": "7"}], _Unv(),
                                   effort_routing="on", routing_second_look=False, escalation_model="big-vlm")
    esc2, esc_resp2 = mock_llm(["garbage"], tmp_path / "b")
    agent2._escalation_planner = Planner(esc2)
    r2 = agent2.run(make_item(tmp_path / "b"))
    assert esc_resp2.prompts == [] and r2.meta["effort"]["route"] == "normal"


def test_deep_planner_builds_separate_llm(tmp_path):
    agent, _ = _routing_agent(tmp_path, [DRAFT], _Unv(), effort_routing="on", escalation_model="mock-big")
    agent.config = {**agent.config, "llm": {"provider": "mock", "model": "mock"}}
    p = agent._deep_planner()
    assert p is not agent.planner and p.llm.model == "mock-big" and agent._deep_planner() is p
    agent.escalation_model = None
    assert agent._deep_planner() is agent.planner


def test_routing_keep_agreed_draft_rule(tmp_path):
    responses = [DRAFT, DRAFT, DRAFT, CALL_COUNT, {"action": "answer", "answer": "9"}]
    agent, _ = _routing_agent(tmp_path, responses, _Unv(), effort_routing="on", routing_second_look=False,
                              routing_keep_agreed_draft=True)
    r = agent.run(make_item(tmp_path))
    assert r.final_answer == "7" and r.meta["final_from"] == "kept_draft" and r.meta["planner_final"] == "9"
    # kural kapalıyken (varsayılan) planner'ın cevabı geçer
    agent2, _ = _routing_agent(tmp_path / "b", responses, _Unv(), effort_routing="on", routing_second_look=False)
    assert agent2.run(make_item(tmp_path / "b")).final_answer == "9"
    # bölünmüş oylarda kural devreye girmez
    agent3, _ = _routing_agent(tmp_path / "c", [SIX, DRAFT, DRAFT, CALL_COUNT, CROP,
                                                {"action": "answer", "answer": "9"}], _Unv(),
                               effort_routing="on", routing_keep_agreed_draft=True)
    assert agent3.run(make_item(tmp_path / "c")).final_answer == "9"


def test_routing_second_look_wiring_with_real_function(tmp_path):
    """_second_look_draft verifiers.second_look'u verifier LLM'iyle çağırır (bölge + 2 okuma)."""
    agent, _ = _routing_agent(tmp_path, [DRAFT, DRAFT, DRAFT], _Unv(), effort_routing="on")
    sl_llm, sl_resp = mock_llm([{"found": False}, {"answer": "7"}, {"answer": "7"}], tmp_path)
    agent._sl_llm = sl_llm
    r = agent.run(make_item(tmp_path))
    assert len(sl_resp.prompts) == 3 and r.stopped_by == "verified"
    assert r.meta["confidence"]["second_look"] == "accept" and r.meta["confidence"]["level"] == "high"
