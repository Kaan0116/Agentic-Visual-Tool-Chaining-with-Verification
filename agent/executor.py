"""Tool registry + güvenli çalıştırma.

- tools/ altındaki Tool alt sınıflarını otomatik bulur (veya açık liste alır)
- params_schema'ya göre parametre doğrular (planner'a geri bildirim için hata listesi döner)
- Aracı ayrı thread'de timeout ile çalıştırır; her hatada Observation(text="HATA: ...") döner
- Koordinat çerçevesi (coord_frame, bkz. tools/_frame.py): norm1000'de planner'ın 0-1000 parametreleri
  araç çalışmadan önce piksele çevrilir (data["_params_px"]); araç gözlem metnini aynı çerçevede yazar;
  çıktı verisinin çerçevedeki kopyası data["view_norm1000"]'e konur. Ham piksel veri verifier'lar için aynen kalır.
- İzinli araç kümesi (allowed): kategoriye göre araç seti (config agent.tools_by_category). None = tüm araçlar.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Iterable, Optional

import numpy as np

from common.discovery import discover_subclasses
from common.types import Observation, Tool
from tools import _frame

log = logging.getLogger(__name__)

_TYPES = {"string": str, "boolean": bool, "array": list, "object": dict}


def discover_tools(package: str = "tools") -> list[Tool]:
    tools = []
    for cls in discover_subclasses(package, Tool):
        if not getattr(cls, "name", ""):
            continue
        try:
            tools.append(cls())
        except Exception as e:  # noqa: BLE001
            log.warning("Araç %s örneklenemedi: %s", cls.__name__, e)
    return tools


def _schema_parts(schema: dict) -> tuple[dict, list]:
    """Hem {"type":"object","properties":{..},"required":[..]} hem de düz {"x": {...}} biçimini kabul et."""
    if not schema:
        return {}, []
    if "properties" in schema:
        return schema.get("properties") or {}, list(schema.get("required") or [])
    props = {k: v for k, v in schema.items() if isinstance(v, dict)}
    return props, [k for k, v in props.items() if v.get("required") is True]


def validate_params(schema: dict, params: dict) -> tuple[list[str], dict]:
    """-> (hatalar, tip-dönüştürülmüş params). Basit JSON-schema alt kümesi."""
    props, required = _schema_parts(schema)
    errors, out = [], {}
    if not isinstance(params, dict):
        return [f"params bir JSON nesnesi olmalı, gelen: {type(params).__name__}"], {}
    for k in required:
        if k not in params:
            errors.append(f"zorunlu parametre eksik: '{k}'")
    for k, v in params.items():
        if k not in props:
            if props or schema.get("additionalProperties") is False:
                errors.append(f"bilinmeyen parametre: '{k}' (geçerli: {sorted(props)})")
            else:
                out[k] = v
            continue
        spec = props[k]
        v, err = _coerce(v, spec.get("type"))
        if err:
            errors.append(f"'{k}': {err}")
            continue
        if "enum" in spec and v not in spec["enum"]:
            errors.append(f"'{k}': {v!r} izin verilen değerlerden değil {spec['enum']}")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in spec and v < spec["minimum"]:
                errors.append(f"'{k}': {v} < minimum {spec['minimum']}")
            if "maximum" in spec and v > spec["maximum"]:
                errors.append(f"'{k}': {v} > maximum {spec['maximum']}")
        out[k] = v
    return errors, out


def _coerce(v, typ):
    if typ is None:
        return v, None
    if isinstance(typ, list):  # ["integer", "null"] gibi
        for t in typ:
            cv, err = _coerce(v, t)
            if err is None:
                return cv, None
        return v, f"tip {typ} bekleniyordu"
    if typ == "null":
        return (None, None) if v is None else (v, "null bekleniyordu")
    if typ == "integer":
        if isinstance(v, bool):
            return v, "integer bekleniyordu"
        if isinstance(v, int):
            return v, None
        if isinstance(v, float) and v.is_integer():
            return int(v), None
        if isinstance(v, str):
            try:
                f = float(v)
                if f.is_integer():
                    return int(f), None
            except ValueError:
                pass
        return v, f"integer bekleniyordu, gelen {v!r}"
    if typ == "number":
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v, None
        if isinstance(v, str):
            try:
                return float(v), None
            except ValueError:
                pass
        return v, f"number bekleniyordu, gelen {v!r}"
    py = _TYPES.get(typ)
    if py and not isinstance(v, py):
        return v, f"{typ} bekleniyordu, gelen {type(v).__name__}"
    return v, None


class ToolExecutor:
    def __init__(self, tools: Optional[Iterable[Tool]] = None, timeout_s: float = 20.0,
                 coord_frame: str = _frame.PIXEL, max_image_side: Optional[int] = None):
        tools = discover_tools() if tools is None else list(tools)
        self.registry: dict[str, Tool] = {}
        for t in tools:
            if t.name in self.registry:
                log.warning("Aynı isimli iki araç: %s (sonuncusu geçerli)", t.name)
            self.registry[t.name] = t
        self.timeout_s = timeout_s
        self.coord_frame = _frame.check_mode(coord_frame)
        self.max_image_side = max_image_side  # SEEN çerçevesi: LLM'e gönderilen görselin uzun kenarı

    def names(self, allowed: Optional[Iterable[str]] = None) -> list[str]:
        """Kayıtlı araçlar; allowed verilirse yalnızca izinliler (kayıt sırası korunur)."""
        if allowed is None:
            return list(self.registry)
        allow = set(allowed)
        return [n for n in self.registry if n in allow]

    def specs(self, allowed: Optional[Iterable[str]] = None) -> list[dict]:
        out = []
        for n in self.names(allowed):
            t = self.registry[n]
            spec = dict(t.spec())
            if self.coord_frame == _frame.NORM and getattr(t, "description_norm1000", ""):
                spec["description"] = t.description_norm1000
            spec["params_schema"] = _frame.planner_schema(spec.get("params_schema") or {}, self.coord_frame)
            out.append(spec)
        return out

    def validate(self, name: str, params: dict, allowed: Optional[Iterable[str]] = None) -> tuple[list[str], dict]:
        names = self.names(allowed)
        if name not in names:
            return [f"bilinmeyen araç: '{name}'. Geçerli araçlar: {sorted(names)}"], params
        return validate_params(self.registry[name].params_schema, params or {})

    def execute(self, name: str, params: dict, image: np.ndarray) -> Observation:
        """params planner'ın çerçevesindedir (coord_frame); piksele çevirme burada yapılır."""
        tool = self.registry.get(name)
        if tool is None:
            return Observation(text=f"HATA: bilinmeyen araç '{name}'")
        box: dict = {}
        frame = _frame.Frame(self.coord_frame, int(image.shape[1]), int(image.shape[0]), self.max_image_side)
        px_params = _frame.params_to_pixels(params or {}, tool.params_schema, frame)

        def _target():
            try:
                with _frame.use(frame):  # araç metni koordinatları bu çerçevede yazar
                    box["obs"] = tool.run(image.copy(), **px_params)
            except Exception as e:  # noqa: BLE001
                box["err"] = f"{type(e).__name__}: {e}"

        t0 = time.perf_counter()
        th = threading.Thread(target=_target, daemon=True, name=f"tool-{name}")
        th.start()
        th.join(self.timeout_s)
        elapsed = time.perf_counter() - t0
        if th.is_alive():  # thread öldürülemez; daemon olduğu için çıkışı engellemez
            return Observation(text=f"HATA: '{name}' {self.timeout_s:.0f} sn süre sınırını aştı",
                               data={"error": "timeout"})
        if "err" in box:
            return Observation(text=f"HATA: '{name}' çalışırken hata: {box['err']}", data={"error": box["err"]})
        obs = box.get("obs")
        if not isinstance(obs, Observation):
            return Observation(text=f"HATA: '{name}' Observation döndürmedi ({type(obs).__name__})")
        if obs.image is not None and not (isinstance(obs.image, np.ndarray) and obs.image.size > 0):
            obs = Observation(text=obs.text + " (UYARI: geçersiz/boş görsel yok sayıldı)", data=obs.data)
        obs.data = dict(obs.data or {})
        obs.data.setdefault("_elapsed_s", round(elapsed, 3))
        if frame.converted:
            if px_params != (params or {}):
                obs.data["_params_px"] = px_params
            if getattr(tool, "output_frames", None):
                obs.data[_frame.VIEW_KEY] = _frame.data_view(obs.data, tool.output_frames, frame)
        return obs
