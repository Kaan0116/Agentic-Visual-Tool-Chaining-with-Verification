"""v4: koordinat çerçevesi (tools/_frame.py), executor dönüşümü, planner'a giden araç tanımları ve döngü."""
import json

import cv2
from common.types import Observation
import numpy as np
import pytest

from agent.executor import ToolExecutor
from agent.loop import Agent
from tests.mocks import make_item, mock_llm
from tools import _frame
from tools.ocr import available_engines
from tools.registry import all_tools

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")


def real_executor(mode="norm1000"):
    return ToolExecutor(list(all_tools().values()), coord_frame=mode)


# ---------------------------------------------------------------- saf dönüşümler
def test_frame_round_trip_by_kind():
    f = _frame.Frame("norm1000", 2000, 500)
    assert f.to_px(500, "x") == 1000 and f.to_px(500, "y") == 250 and f.to_px(100, "len") == 50
    assert f.to_px([100, 200, 300, 400], "box") == [200, 100, 600, 200]
    assert f.to_norm([200, 100, 600, 200], "box") == [100, 200, 300, 400]
    assert f.to_norm([1000, 250], "pt") == [500, 500]
    assert f.to_norm([1000, 250, 50], "circle") == [500, 500, 100]
    assert f.to_norm([0, 2000], "x") == [0, 1000]  # liste: eleman eleman
    assert f.to_norm(None, "x") is None and f.to_norm("abc", "x") == "abc"
    p = _frame.Frame("pixel", 2000, 500)
    assert p.to_px(500, "x") == 500 and p.to_norm([1, 2, 3, 4], "box") == [1, 2, 3, 4]


def test_seen_frame_scales_only_downscaled_images():
    f = _frame.Frame("seen", 3136, 1000, 1568)  # gösterilen: 1568x500
    assert f.converted and f.seen_scale == 0.5 and f.seen_size == (1568, 500)
    assert f.to_px([100, 50, 300, 250], "box") == [200, 100, 600, 500]
    assert f.to_norm([200, 100, 600, 500], "box") == [100, 50, 300, 250] and f.to_px(10, "len") == 20
    small = _frame.Frame("seen", 800, 600, 1568)  # küçültülmüyor: piksel ile aynı
    assert not small.converted and small.to_px([1, 2, 3, 4], "box") == [1, 2, 3, 4]
    assert not _frame.Frame("seen", 3000, 3000, None).converted  # sınır yoksa küçültme yok


def test_executor_crop_seen_frame():
    img = np.zeros((1000, 3136, 3), np.uint8)
    ex = ToolExecutor(list(all_tools().values()), coord_frame="seen", max_image_side=1568)
    obs = ex.execute("crop", {"x1": 100, "y1": 50, "x2": 300, "y2": 250}, img)
    assert obs.image.shape[:2] == (400, 400) and obs.data["bbox"] == [200, 100, 600, 500]
    assert obs.data["view_norm1000"]["bbox"] == [100, 50, 300, 250]  # planner'a gösterilen kopya
    assert "[100, 50, 300, 250]" in obs.text


def test_loop_seen_frame_lists_shown_sizes(tmp_path):
    agent, resp = _norm_agent(tmp_path, [{"action": "answer", "answer": "7"}], mode="seen")
    agent.planner.max_image_side = 40  # 80x60 görsel modele 40x30 gösterilir
    agent.run(make_item(tmp_path))
    assert "EXACTLY AS YOU SEE IT" in resp.prompts[0][0]
    assert "shown to you at 40x30 px (full resolution 80x60)" in resp.prompts[0][1]


def test_check_mode():
    assert _frame.check_mode(None) == "pixel" and _frame.check_mode("NORM1000") == "norm1000"
    with pytest.raises(ValueError):
        _frame.check_mode("relative")


def test_params_to_pixels_crop_ocr_draw():
    tools = all_tools()
    f = _frame.Frame("norm1000", 2000, 500)
    crop = _frame.params_to_pixels({"x1": 100, "y1": 200, "x2": 300, "y2": 400, "padding": 10},
                                   tools["crop"].params_schema, f)
    assert crop == {"x1": 200, "y1": 100, "x2": 600, "y2": 200, "padding": 5}  # padding kısa kenara göre
    ocr = _frame.params_to_pixels({"x1": 0, "y1": 0, "x2": 500, "y2": 1000, "upscale": 2},
                                  tools["ocr"].params_schema, f)
    assert ocr == {"x1": 0, "y1": 0, "x2": 1000, "y2": 500, "upscale": 2}  # upscale çerçeve dışı
    h = _frame.params_to_pixels({"shape": "hline", "positions": [500, 1000]}, tools["draw"].params_schema, f)
    v = _frame.params_to_pixels({"shape": "vline", "positions": [500, 1000]}, tools["draw"].params_schema, f)
    assert h["positions"] == [250, 500] and v["positions"] == [1000, 2000]  # eksen 'shape'e göre
    c = _frame.params_to_pixels({"shape": "circle", "x1": 500, "y1": 500, "radius": 100},
                                tools["draw"].params_schema, f)
    assert c == {"shape": "circle", "x1": 1000, "y1": 250, "radius": 50}
    # area parametreleri piksel kalır
    cc = _frame.params_to_pixels({"min_area": 50}, tools["count_components"].params_schema, f)
    assert cc == {"min_area": 50}
    # pixel modunda dokunulmaz
    assert _frame.params_to_pixels({"x1": 100}, tools["crop"].params_schema,
                                   _frame.Frame("pixel", 2000, 500)) == {"x1": 100}


def test_data_view_converts_nested_paths_and_keeps_raw():
    f = _frame.Frame("norm1000", 200, 100)
    data = {"count": 2, "objects": [{"bbox": [20, 10, 40, 30], "center": [30, 20], "area": 400}],
            "_c": 1, "lines": [{"text": "A", "bbox": [0, 0, 200, 100]}]}
    view = _frame.data_view(data, {"objects[].bbox": "box", "objects[].center": "pt", "lines[].bbox": "box"}, f)
    assert view["objects"][0] == {"bbox": [100, 100, 200, 300], "center": [150, 200], "area": 400}
    assert view["lines"][0]["bbox"] == [0, 0, 1000, 1000] and "_c" not in view
    assert data["objects"][0]["bbox"] == [20, 10, 40, 30]  # ham veri değişmedi


def test_planner_schema_hides_frame_and_rewrites_descriptions():
    schema = all_tools()["crop"].params_schema
    norm = _frame.planner_schema(schema, "norm1000")
    px = _frame.planner_schema(schema, "pixel")
    assert all("frame" not in v for v in norm["properties"].values())
    assert all("frame" not in v for v in px["properties"].values())
    assert "0-1000" in norm["properties"]["x1"]["description"] and "pixels" not in norm["properties"]["x1"]["description"]
    assert px["properties"]["x1"]["description"] == schema["properties"]["x1"]["description"]
    assert "frame" in schema["properties"]["x1"]  # orijinal şema değişmedi


def test_executor_specs_use_frame_descriptions():
    ex = real_executor("norm1000")
    specs = {s["name"]: s for s in ex.specs()}
    assert "0-1000" in specs["crop"]["description"] and "0-1000" in specs["ocr"]["description"]
    assert "0-1000" in specs["draw"]["params_schema"]["properties"]["positions"]["description"]
    assert "frame" not in json.dumps(specs)
    px = {s["name"]: s for s in real_executor("pixel").specs()}
    assert px["crop"]["description"] == all_tools()["crop"].description


# ---------------------------------------------------------------- executor uçtan uca
def test_executor_crop_norm1000_text_from_converted_data():
    img = np.zeros((100, 200, 3), np.uint8)
    obs = real_executor().execute("crop", {"x1": 100, "y1": 200, "x2": 600, "y2": 800}, img)
    assert obs.image.shape[:2] == (60, 100)
    assert obs.data["bbox"] == [20, 20, 120, 80]  # ham piksel (verifier'lar için)
    assert obs.data["_params_px"] == {"x1": 20, "y1": 20, "x2": 120, "y2": 80}
    assert obs.data["view_norm1000"]["bbox"] == [100, 200, 600, 800]
    assert "[100, 200, 600, 800]" in obs.text and "0-1000" in obs.text and "(20,20)" not in obs.text


def test_executor_pixel_mode_unchanged():
    img = np.zeros((100, 200, 3), np.uint8)
    obs = real_executor("pixel").execute("crop", {"x1": 20, "y1": 20, "x2": 120, "y2": 80}, img)
    assert obs.data["bbox"] == [20, 20, 120, 80] and "view_norm1000" not in obs.data
    assert "_params_px" not in obs.data and "[20, 20, 120, 80]" in obs.text


def test_executor_draw_positions_and_labels():
    img = np.zeros((200, 400, 3), np.uint8)
    obs = real_executor().execute("draw", {"shape": "hline", "positions": [500]}, img)
    assert obs.data["y"] == [100] and obs.data["view_norm1000"]["y"] == [500]
    assert "y=[500]" in obs.text
    assert obs.image[100, 200].tolist() == [0, 0, 255]  # çizgi piksel 100'de
    obs = real_executor().execute("draw", {"shape": "circle", "x1": 500, "y1": 500, "radius": 100}, img)
    assert obs.data["center"] == [200, 100] and obs.data["radius"] == 20
    assert obs.data["view_norm1000"]["center"] == [500, 500] and obs.data["view_norm1000"]["radius"] == 100
    assert "[500, 500]" in obs.text and "100/1000" in obs.text


def test_executor_count_components_view():
    mask = np.zeros((100, 200), np.uint8)
    mask[10:30, 20:40] = 255
    obs = real_executor().execute("count_components", {"annotate": False}, mask)
    assert obs.data["objects"][0]["bbox"] == [20, 10, 40, 30]
    assert obs.data["view_norm1000"]["objects"][0]["bbox"] == [100, 100, 200, 300]


def test_executor_detect_circles_view_and_text():
    img = np.full((300, 600, 3), 255, np.uint8)
    cv2.circle(img, (300, 150), 60, (0, 0, 0), 4)
    obs = real_executor().execute("detect_shapes", {"shape": "circle", "min_radius": 150, "max_radius": 250}, img)
    assert obs.data["_params_px"]["min_radius"] == 45 and obs.data["_params_px"]["max_radius"] == 75
    assert obs.data["count"] >= 1
    x, y, r = obs.data["circles"][0]
    assert obs.data["view_norm1000"]["circles"][0] == [round(x / 600 * 1000), round(y / 300 * 1000),
                                                      round(r / 300 * 1000)]
    assert "/1000 of the shorter side" in obs.text


@needs_ocr
def test_executor_ocr_region_and_boxes_in_frame():
    img = np.full((200, 800, 3), 255, np.uint8)
    cv2.putText(img, "HELLO 42", (420, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    obs = real_executor().execute("ocr", {"x1": 500, "y1": 0, "x2": 1000, "y2": 1000}, img)
    assert obs.data["region"] == [400, 0, 800, 200] and obs.data["view_norm1000"]["region"] == [500, 0, 1000, 1000]
    assert "42" in obs.data["full_text"]  # OCR "HELL0" okuyabiliyor; konu çerçeve
    bb = obs.data["lines"][0]["bbox"]
    vb = obs.data["view_norm1000"]["lines"][0]["bbox"]
    assert vb == [round(bb[0] / 800 * 1000), round(bb[1] / 200 * 1000), round(bb[2] / 800 * 1000),
                  round(bb[3] / 200 * 1000)]
    assert str(vb) in obs.text and "in region [500, 0, 1000, 1000]" in obs.text


def test_clamp_error_message_uses_frame():
    img = np.zeros((100, 200, 3), np.uint8)
    obs = real_executor().execute("crop", {"x1": 1200, "y1": 0, "x2": 1500, "y2": 100}, img)
    assert obs.text.startswith("HATA") and "0-1000" in obs.text


# ---------------------------------------------------------------- döngü
def _norm_agent(tmp_path, responses, mode="norm1000", **acfg):
    llm, resp = mock_llm(responses, tmp_path)
    config = {"agent": {"runs_dir": str(tmp_path / "runs"), "max_steps": 4, "coord_frame": mode, **acfg}}
    agent = Agent(llm=llm, executor=real_executor(mode), verifier_lookup=lambda c: None, config=config,
                  run_id="frames")
    return agent, resp


def test_loop_norm1000_converts_and_shows_frame(tmp_path):
    crop = {"thought": "zoom", "action": "call_tool", "tool": "crop",
            "params": {"x1": 0, "y1": 0, "x2": 500, "y2": 500}}
    agent, resp = _norm_agent(tmp_path, [crop, {"action": "answer", "answer": "7"}])
    r = agent.run(make_item(tmp_path))  # 80x60 görsel
    s = r.steps[0]
    assert s.params == {"x1": 0, "y1": 0, "x2": 500, "y2": 500}  # planner'ın dili
    assert s.data["bbox"] == [0, 0, 40, 30] and s.data["view_norm1000"]["bbox"] == [0, 0, 500, 500]
    assert '"bbox": [0, 0, 500, 500]' in s.observation_text and "[0, 0, 40, 30]" not in s.observation_text
    system = resp.prompts[0][0]
    assert "0-1000 RELATIVE" in system and "{{coord_rule}}" not in system
    assert "0-1000 relative" in resp.prompts[0][1]  # step prompt'taki hatırlatma
    assert r.meta["coord_frame"] == "norm1000"


def test_loop_pixel_mode_keeps_v3_prompt_and_box_fix(tmp_path):
    crop = {"thought": "zoom", "action": "call_tool", "tool": "crop", "params": {"x1": 0, "y1": 0, "x2": 40, "y2": 30}}
    ocr_orig = {"thought": "read", "action": "call_tool", "tool": "crop", "params": {"x1": 0, "y1": 0, "x2": 70, "y2": 50}}
    agent, resp = _norm_agent(tmp_path, [crop, ocr_orig, {"action": "answer", "answer": "7"}], mode="pixel")
    r = agent.run(make_item(tmp_path))
    assert "Pixel coordinates refer to the image the tool runs on" in resp.prompts[0][0]
    assert r.steps[1].params.get("source") == "original"  # _box_frame_fix pixel modunda çalışıyor


def test_loop_norm1000_disables_box_frame_fix(tmp_path):
    crop = {"thought": "zoom", "action": "call_tool", "tool": "crop", "params": {"x1": 0, "y1": 0, "x2": 500, "y2": 500}}
    crop2 = {"thought": "again", "action": "call_tool", "tool": "crop",
             "params": {"x1": 0, "y1": 0, "x2": 900, "y2": 900}}
    agent, _ = _norm_agent(tmp_path, [crop, crop2, {"action": "answer", "answer": "7"}])
    r = agent.run(make_item(tmp_path))
    assert "source" not in r.steps[1].params and not r.steps[1].data.get("_auto_original")
    assert r.steps[1].data["bbox"] == [0, 0, 36, 27]  # 40x30 çalışma görselinin %90'ı


def test_claude_config_v5_behaviour():
    """configs/claude.yaml (v5): seen çerçeve, free kapı, onaylı taslakta dur, tüm araçlar; planner promptu
    bozulmaları (döndürme, ayna, gürültü) önce düzeltmeyi ve metni özgün yazısıyla vermeyi söyler."""
    from agent.planner import Planner
    from common.config import load_config, resolve_path
    cfg = load_config(resolve_path("configs/claude.yaml"))
    a = cfg["agent"]
    assert a["coord_frame"] == "seen" and a["change_policy"] == "free" and a["verify_draft_stop"] is True
    assert a["auto_diagnose"] is True
    # ölçülmemiş araç planner'a kendiliğinden görünmesin: liste açık, seçmeli araçlar dışarıda
    for cat in ("ocr", "chart", "counting", "general"):
        assert len(a["tools_by_category"][cat]) == 18
        assert not {"read_chart", "count_objects", "zoom_text"} & set(a["tools_by_category"][cat])
    assert cfg["verifiers"]["coord_frame"] == "pixel"
    assert cfg["verifiers"]["second_look"] is False and cfg["llm"]["provider"] == "anthropic"
    llm, _ = mock_llm(["{}"])
    system = Planner(llm, coord_frame="seen").system_prompt
    assert "EXACTLY AS YOU SEE IT" in system and "{{" not in system
    assert "mirroring" in system and "median" in system and "original script" in system
    assert "Pixel coordinates refer to the image the tool runs on" in Planner(llm, coord_frame="pixel").system_prompt
    # pixel modunda executor şemaları "frame" işareti dışında aynı
    specs = {s["name"]: s for s in real_executor("pixel").specs()}
    assert specs["crop"]["params_schema"]["properties"]["x1"]["description"] == "left edge, pixels"


def test_loop_analysis_annotation_is_display_only(tmp_path):
    """count_components'ın ek açıklamalı görseli planner'a gösterilir ama çalışma görseli olmaz: ikinci
    count_components aynı maskede çalışır (önceden renkli ek açıklamayı yeniden eşikliyordu, counting_37)."""
    thr = {"thought": "mask", "action": "call_tool", "tool": "threshold", "params": {"method": "otsu"}}
    cc = {"thought": "count", "action": "call_tool", "tool": "count_components", "params": {"min_area": 1}}
    cc2 = {"thought": "count again", "action": "call_tool", "tool": "count_components",
           "params": {"min_area": 1, "split_touching": True}}
    agent, resp = _norm_agent(tmp_path, [thr, cc, cc2, {"action": "answer", "answer": "7"}], mode="pixel")
    r = agent.run(make_item(tmp_path))
    assert r.steps[1].data.get("_display_only") and not r.steps[1].data.get("_produced_image")
    assert r.steps[2].data["count"] == r.steps[1].data["count"]  # aynı maske, aynı sayı
    assert "ANNOTATED result of the last analysis tool" in resp.prompts[2][1]
    assert "annotated view only; the working image is unchanged" in resp.prompts[2][1]
    assert "total white area" in r.steps[1].observation_text


def test_loop_auto_diagnose_runs_before_planner_without_llm_call(tmp_path):
    """auto_diagnose: teşhis planner'ın ilk isteminde gözlem olarak durur, LLM çağrısı ve araç hakkı sayılmaz."""
    crop = {"thought": "zoom", "action": "call_tool", "tool": "crop", "params": {"x1": 0, "y1": 0, "x2": 40, "y2": 30}}
    agent, resp = _norm_agent(tmp_path, [crop, {"action": "answer", "answer": "7"}], mode="pixel",
                              auto_diagnose=True, min_tool_calls=1)
    r = agent.run(make_item(tmp_path))
    assert [s.tool for s in r.steps] == ["diagnose", "crop", "answer"] and r.steps[0].data["_auto"]
    assert "action: diagnose" in resp.prompts[0][1] and r.n_calls == 2
    assert r.meta["n_tool_calls"] == 1 and r.meta["auto_diagnose"] is True


def test_auto_diagnose_failure_is_recorded_not_silent(tmp_path, monkeypatch):
    """Teşhis aracı başarısız olursa (ör. süre sınırı) döngü sürer, ama nedeni meta'ya yazılır."""
    agent, _ = _norm_agent(tmp_path, [{"action": "answer", "answer": "7"}], mode="pixel",
                           auto_diagnose=True, min_tool_calls=0)
    real = agent.executor.execute
    monkeypatch.setattr(agent.executor, "execute", lambda name, *a, **k: Observation(
        text="HATA: 'diagnose' 20 sn süre sınırını aştı") if name == "diagnose" else real(name, *a, **k))
    r = agent.run(make_item(tmp_path))
    assert r.final_answer == "7" and "diagnose" not in [s.tool for s in r.steps]
    assert "süre sınırı" in r.meta["auto_diagnose_error"]
