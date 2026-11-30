import numpy as np

from agent.executor import ToolExecutor, discover_tools, validate_params
from tests.mocks import FailingTool, MockCountTool, MockCropTool, SlowTool

IMG = np.zeros((50, 60, 3), np.uint8)


def test_validate_params():
    schema = MockCropTool.params_schema
    errs, out = validate_params(schema, {"x": 1, "y": "2", "w": 10.0, "h": 5})
    assert errs == [] and out == {"x": 1, "y": 2, "w": 10, "h": 5}
    errs, _ = validate_params(schema, {"x": -1, "y": 0, "w": 1, "foo": 3})
    assert any("minimum" in e for e in errs)
    assert any("bilinmeyen parametre" in e for e in errs)
    assert any("'h'" in e for e in errs)
    errs, _ = validate_params({"mode": {"type": "string", "enum": ["a", "b"]}}, {"mode": "c"})
    assert errs and "izin verilen" in errs[0]


def test_registry_and_validate_unknown_tool():
    ex = ToolExecutor([MockCountTool(), MockCropTool()])
    assert {s["name"] for s in ex.specs()} == {"count_blobs", "crop"}
    errs, _ = ex.validate("nope", {})
    assert "bilinmeyen araç" in errs[0]


def test_execute_ok_and_image_output():
    ex = ToolExecutor([MockCropTool()])
    obs = ex.execute("crop", {"x": 0, "y": 0, "w": 10, "h": 20}, IMG)
    assert obs.image.shape == (20, 10, 3) and "_elapsed_s" in obs.data


def test_execute_error_and_timeout():
    ex = ToolExecutor([FailingTool(), SlowTool()], timeout_s=0.2)
    obs = ex.execute("explode", {}, IMG)
    assert obs.text.startswith("HATA") and "boom" in obs.text
    obs = ex.execute("slow", {}, IMG)
    assert obs.text.startswith("HATA") and "süre sınırı" in obs.text
    assert ex.execute("missing", {}, IMG).text.startswith("HATA")


def test_tool_does_not_mutate_input():
    class Mutator(MockCropTool):
        name = "mut"

        def run(self, image, **kw):
            image[:] = 255
            return super().run(image, 0, 0, 2, 2)

    img = np.zeros((5, 5, 3), np.uint8)
    ToolExecutor([Mutator()]).execute("mut", {}, img)
    assert img.max() == 0


def test_discover_tools_runs():
    # tools/ altında henüz gerçek araç olmayabilir; çökmemeli
    assert isinstance(discover_tools(), list)
