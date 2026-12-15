"""Araç kaydı ve ajan executor'ı ile entegrasyon."""
import numpy as np
import pytest

from agent.executor import ToolExecutor
from tools.registry import all_tools, get_tool, tool_specs

EXPECTED = {"crop", "resize", "rotate", "convert_color", "enhance", "filter", "threshold", "color_mask",
            "morphology", "edge_detect", "count_components", "find_contours", "detect_shapes", "draw", "ocr",
            "diagnose", "check_orientation", "auto_fix", "read_chart", "count_objects", "zoom_text"}


def test_registry_finds_all_tools():
    assert set(all_tools()) == EXPECTED
    with pytest.raises(KeyError):
        get_tool("nope")


def test_executor_discovers_same_tools():
    assert set(ToolExecutor().registry) == EXPECTED


@pytest.mark.parametrize("spec", tool_specs(), ids=lambda s: s["name"])
def test_spec_is_well_formed(spec):
    assert spec["description"] and len(spec["description"]) < 600
    schema = spec["params_schema"]
    assert schema.get("type") == "object"
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        assert k in props
    for k, p in props.items():
        assert "type" in p and p.get("description"), f"{spec['name']}.{k}"
        if "default" in p and "enum" in p:
            assert p["default"] in p["enum"]
        if "default" in p and "minimum" in p:
            assert p["default"] >= p["minimum"]
        if "default" in p and "maximum" in p:
            assert p["default"] <= p["maximum"]


# Her araç için executor üzerinden geçerli bir çağrı (doğrulama + zaman aşımı + hata yakalama)
CALLS = [
    ("crop", {"x1": 0, "y1": 0, "x2": 30, "y2": 30}),
    ("resize", {"scale": 2}),
    ("rotate", {"angle": 90}),
    ("convert_color", {"mode": "gray"}),
    ("enhance", {"method": "clahe"}),
    ("filter", {"method": "median"}),
    ("threshold", {"method": "otsu"}),
    ("color_mask", {"color": "white"}),
    ("morphology", {"op": "close"}),
    ("edge_detect", {}),
    ("count_components", {}),
    ("find_contours", {"approx_epsilon": 0.02}),
    ("detect_shapes", {"shape": "line"}),
    ("draw", {"shape": "hline", "positions": [10]}),
]


@pytest.mark.parametrize("name,params", CALLS, ids=[c[0] for c in CALLS])
def test_tools_run_through_executor(name, params):
    img = np.zeros((64, 64, 3), np.uint8)
    img[16:48, 16:48] = 255
    ex = ToolExecutor()
    errs, p = ex.validate(name, params)
    assert not errs
    obs = ex.execute(name, p, img)
    assert not obs.text.startswith("HATA"), obs.text
    assert img[0, 0].tolist() == [0, 0, 0] and img[20, 20].tolist() == [255, 255, 255]  # girdi değişmedi


def test_executor_reports_bad_params():
    ex = ToolExecutor()
    errs, _ = ex.validate("threshold", {"method": "magic"})
    assert errs
    obs = ex.execute("crop", {"x1": 500, "y1": 500, "x2": 600, "y2": 600}, np.zeros((10, 10, 3), np.uint8))
    assert obs.text.startswith("HATA") and "empty or outside" in obs.text


def test_registries_are_thread_safe_on_first_use(monkeypatch):
    """agent.run --workers: ilk kullanımda paralel thread'ler yarım dolu sözlük görmemeli
    (önceden bir thread "chart kategorisi için verifier yok" deyip verifier'sız koşuyordu)."""
    from concurrent.futures import ThreadPoolExecutor

    import tools.registry as treg
    import verifiers.registry as vreg

    monkeypatch.setattr(treg, "_tools", None)
    monkeypatch.setattr(vreg, "_auto", None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tool_sets = list(pool.map(lambda _: frozenset(treg.all_tools()), range(16)))
        verifier_sets = list(pool.map(lambda _: frozenset(vreg.all_verifiers()), range(16)))
    assert set(tool_sets) == {frozenset(EXPECTED)}
    assert len(set(verifier_sets)) == 1 and {"ocr", "chart", "counting"} <= verifier_sets[0]
