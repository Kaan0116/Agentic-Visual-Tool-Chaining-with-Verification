"""v4: kategoriye göre araç seti (agent.tools_by_category) ve araç zinciri analizinin bunu dikkate alması."""
import yaml

from agent.executor import ToolExecutor
from agent.loop import Agent
from common.config import resolve_path
from eval.toolchain_analysis import item_row, reachable_families
from tests.mocks import MockCountTool, MockCropTool, make_item, mock_llm
from tools.registry import all_tools


def _agent(tmp_path, responses, tbc):
    llm, resp = mock_llm(responses, tmp_path)
    config = {"agent": {"runs_dir": str(tmp_path / "runs"), "max_steps": 3, "tools_by_category": tbc}}
    ex = ToolExecutor([MockCountTool(7), MockCropTool()])
    return Agent(llm=llm, executor=ex, verifier_lookup=lambda c: None, config=config, run_id="ts"), resp


def test_executor_filters_specs_and_validation():
    ex = ToolExecutor([MockCountTool(7), MockCropTool()])
    assert [s["name"] for s in ex.specs(["crop"])] == ["crop"]
    assert len(ex.specs()) == 2
    errs, _ = ex.validate("count_blobs", {"threshold": 1}, ["crop"])
    assert errs and "bilinmeyen araç" in errs[0] and "['crop']" in errs[0]
    assert ex.validate("count_blobs", {"threshold": 1})[0] == []


def test_planner_sees_only_category_tools_and_forbidden_tool_is_invalid(tmp_path):
    count = {"thought": "count", "action": "call_tool", "tool": "count_blobs", "params": {"threshold": 9}}
    agent, resp = _agent(tmp_path, [count, count, {"action": "answer", "answer": "7"}],
                         {"counting": ["crop"], "ocr": ["count_blobs"]})
    r = agent.run(make_item(tmp_path))  # counting
    prompt = resp.prompts[0][1]
    assert "- crop:" in prompt and "- count_blobs:" not in prompt
    assert r.steps[0].tool == "invalid" and "bilinmeyen araç" in r.steps[0].observation_text
    assert r.meta["tools_allowed"] == ["crop"]


def test_category_without_entry_gets_all_tools(tmp_path):
    agent, resp = _agent(tmp_path, [{"action": "answer", "answer": "7"}], {"ocr": ["crop"]})
    r = agent.run(make_item(tmp_path))
    assert "- crop:" in resp.prompts[0][1] and "- count_blobs:" in resp.prompts[0][1]
    assert r.meta["tools_allowed"] is None


def test_config_tool_sets_use_registered_tools():
    cfg = yaml.safe_load(resolve_path("config.yaml").read_text(encoding="utf-8"))
    tbc = cfg["agent"]["tools_by_category"]
    names = set(all_tools())
    assert set(tbc) == {"ocr", "chart", "counting"}
    for cat, tools in tbc.items():
        assert set(tools) <= names, cat
    assert "count_components" in tbc["counting"] and "count_components" not in tbc["ocr"]


def test_toolchain_excludes_unreachable_reference_families():
    from common.types import Item
    it = Item("ocr_1", "", "q", "x", "ocr", {"gt_toolchain": ["Crop", "Watershed", "Binarize"]})
    steps = [{"tool": "crop", "params": {}}, {"tool": "threshold", "params": {}}]
    base = {"item_id": it.id, "category": "ocr", "correct": True, "item": it, "steps": steps}
    unrestricted = item_row({**base, "meta": {}})
    restricted = item_row({**base, "meta": {"tools_allowed": ["crop", "threshold", "ocr"]}})
    assert unrestricted["missed"] == ["watershed"] and unrestricted["recall"] < 1
    assert restricted["missed"] == [] and restricted["recall"] == 1.0 and restricted["unavailable"] == ["watershed"]
    assert reachable_families(None) is None
    assert reachable_families(["rotate"]) == {"rotate", "flip"}
