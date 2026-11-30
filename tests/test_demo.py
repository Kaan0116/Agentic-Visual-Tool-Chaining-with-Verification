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
