import numpy as np
import pytest

pytest.importorskip("gradio")

from agent.executor import ToolExecutor  # noqa: E402
from agent.loop import Agent  # noqa: E402
from demo.app import build_app, make_runner, parse_options  # noqa: E402
from tests.mocks import MockCountTool, MockCountVerifier, MockCropTool, mock_llm  # noqa: E402


def test_parse_options():
    assert parse_options("A: 3\nB. 7; C) 9") == {"A": "3", "B": "7", "C": "9"}
    assert parse_options("") == {}


def test_runner_streams_steps(tmp_path):
    llm, _ = mock_llm([{"thought": "zoom", "action": "call_tool", "tool": "crop",
                        "params": {"x": 0, "y": 0, "w": 20, "h": 20}},
                       {"thought": "count", "action": "call_tool", "tool": "count_blobs", "params": {"threshold": 9}},
                       {"thought": "done", "action": "answer", "answer": "7"},
                       "7"], tmp_path)  # son "7" = baseline cevabı
    agent = Agent(llm=llm, executor=ToolExecutor([MockCropTool(), MockCountTool(7)]),
                  verifier_lookup=lambda c: MockCountVerifier(),
                  config={"agent": {"runs_dir": str(tmp_path / "runs")}}, run_id="demo_test")
    run = make_runner(agent)
    img = np.zeros((40, 40, 3), np.uint8)
    outs = list(run(img, "How many?", "", "counting", 5, True, False))
    steps_md, gallery, final, baseline, stats = outs[-1]
    assert final == "7" and "verified" in stats and "ONAY" in steps_md and len(gallery) == 1
    assert len(outs) >= 4  # adım adım güncellendi


def test_build_app_mock(tmp_path):
    cfg = {"llm": {"provider": "mock", "model": "mock", "log_path": None},
           "agent": {"runs_dir": str(tmp_path / "runs")}}
    assert build_app(cfg) is not None


def _demo_agent(tmp_path, responses, verifier):
    llm, resp = mock_llm(responses, tmp_path)
    agent = Agent(llm=llm, executor=ToolExecutor([MockCropTool(), MockCountTool(7)]),
                  verifier_lookup=lambda c: verifier,
                  config={"agent": {"runs_dir": str(tmp_path / "runs")}}, run_id="demo_test")
    return agent, resp


def test_runner_auto_category_routes_by_rules(tmp_path):
    """auto: 'How many ...' -> counting verifier'ı; yönlendirme için LLM çağrılmaz."""
    v = MockCountVerifier()
    agent, resp = _demo_agent(tmp_path, [{"thought": "count", "action": "call_tool", "tool": "count_blobs",
                                          "params": {"threshold": 9}},
                                         {"thought": "done", "action": "answer", "answer": "7"}], v)
    outs = list(make_runner(agent)(np.zeros((40, 40, 4), np.uint8), "How many blobs are in the image?", "",
                                   "auto", 5, True, False))  # RGBA girdi de kabul edilir
    steps_md, gallery, final, baseline, stats = outs[-1]
    assert final == "7" and "counting (rule" in stats and "verified" in stats
    assert len(resp.prompts) == 2 and v.seen_items[0].category == "counting"


def test_runner_general_skips_verifier(tmp_path):
    v = MockCountVerifier()
    agent, resp = _demo_agent(tmp_path, [{"category": "general"},
                                         {"thought": "look", "action": "answer", "answer": "red"}], v)
    outs = list(make_runner(agent)(np.zeros((40, 40), np.uint8), "What color is the car?", "", "auto", 5, True,
                                   False))
    steps_md, gallery, final, baseline, stats = outs[-1]
    assert final == "red" and "general (llm" in stats and "planner_stop" in stats and not v.seen_items
    assert resp.prompts[0][2] == 0  # yönlendirme çağrısı yalnız metin
    # açık seçim: LLM yönlendirmesi yok
    agent2, resp2 = _demo_agent(tmp_path, [{"thought": "look", "action": "answer", "answer": "red"}], v)
    outs = list(make_runner(agent2)(np.zeros((40, 40, 3), np.uint8), "What color is the car?", "", "general", 5,
                                    True, False))
    assert outs[-1][2] == "red" and len(resp2.prompts) == 1 and "general (user" in outs[-1][4]
