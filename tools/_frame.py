"""Koordinat çerçevesi: planner'ın konuştuğu koordinat dili ile araçların piksel dünyası arasındaki çeviri.

İki çerçeve (config agent.coord_frame):
  - "pixel":    koordinatlar aracın çalıştığı görselin pikselidir (v3 davranışı; Claude için).
  - "norm1000": koordinatlar aracın çalıştığı görsele göre 0-1000 GÖRELİDİR: (0,0) sol üst, (1000,1000) sağ alt.
                Qwen3-VL'nin doğal çerçevesi budur (Qwen3-VL grounding cookbook: Qwen2.5-VL'deki mutlak
                pikselden 0-1000 göreli koordinata geçildi). Model görseli küçültülmüş görse de 0-1000 değişmez.

Eksen türleri ("kind"):
  x, y   -> genişliğe / yüksekliğe göre        len    -> kısa kenara göre (yarıçap, kenar payı, uzunluk)
  box    -> [x1, y1, x2, y2]                    pt     -> [x, y]            circle -> [x, y, r]

Araçlar parametrelerinin eksenini params_schema'da işaretler: {"type": "number", "frame": "x"}. Değeri başka bir
parametreye bağlı olan liste için: {"frame": {"by": "shape", "map": {"hline": "y", "vline": "x"}}}.
Çıktı verisindeki koordinatlar Tool.output_frames ile işaretlenir: {"objects[].bbox": "box", "region": "box"}.

Alanlar (min_area, max_area, "area") her iki çerçevede de PİKSELDİR: alan 2 boyutlu, 0-1000 karşılığı sezgisel
değil; araçlar alanları zaten piksel olarak raporluyor ve planner eşiği o sayılardan seçiyor. Planner promptunda
görsel boyutları yazılıdır.

Gözlem metni: araçlar koordinatları fbox/fpt/fx/fy/flen ile biçimlendirir. Executor aracı çalıştırırken geçerli
çerçeveyi (mod + girdi görselinin boyutu) bir contextvar'a koyar; böylece metin dönüştürülmüş değerlerden
üretilir. Çerçeve verilmemişse (verifier'lar, testler, doğrudan çağrılar) piksel biçimi kullanılır.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional

PIXEL = "pixel"
NORM = "norm1000"
SEEN = "seen"  # v5 (Claude): modelin GÖRDÜĞÜ (gönderilmeden önce küçültülmüş) görselin pikseli; kod ölçekler
FRAMES = (PIXEL, NORM, SEEN)
SCALE = 1000
VIEW_KEY = "view_norm1000"  # Observation.data içinde planner'a gösterilen dönüştürülmüş kopya


def check_mode(mode: Optional[str]) -> str:
    m = (mode or PIXEL).strip().lower()
    if m not in FRAMES:
        raise ValueError(f"coord_frame {mode!r} geçersiz; {FRAMES} olmalı")
    return m


@dataclass(frozen=True)
class Frame:
    mode: str
    w: int
    h: int
    max_side: Optional[int] = None  # SEEN: LLM'e gönderilirken uzun kenarın küçültüldüğü değer (llm.max_image_side)

    @property
    def norm(self) -> bool:
        return self.mode == NORM

    @property
    def converted(self) -> bool:
        """Planner'ın koordinatları aracın pikselinden farklı mı (dönüşüm gerekir mi)?"""
        return self.mode == NORM or (self.mode == SEEN and self.seen_scale < 1.0)

    @property
    def seen_scale(self) -> float:
        """SEEN: gösterilen boyut / gerçek boyut (common.images.resize_max_side ile aynı kural)."""
        if self.mode != SEEN or not self.max_side or max(self.w, self.h) <= self.max_side:
            return 1.0
        return self.max_side / max(self.w, self.h)

    @property
    def seen_size(self) -> tuple[int, int]:
        s = self.seen_scale
        return (max(1, round(self.w * s)), max(1, round(self.h * s))) if s < 1.0 else (self.w, self.h)

    def _size(self, axis: str) -> float:
        return float({"x": self.w, "y": self.h, "len": min(self.w, self.h)}[axis])

    def to_norm(self, v: Any, kind: str) -> Any:
        """Piksel -> çerçeve (pixel modunda olduğu gibi döner)."""
        return _convert(v, kind, self, to_px=False)

    def to_px(self, v: Any, kind: str) -> Any:
        """Çerçeve -> piksel."""
        return _convert(v, kind, self, to_px=True)


def _scalar(v: Any, axis: str, frame: Frame, to_px: bool) -> Any:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    if not frame.converted:
        return v
    if frame.mode == SEEN:
        sc = frame.seen_scale
        return round(v / sc) if to_px else round(v * sc)
    size = max(1.0, frame._size(axis))
    return round(v / SCALE * size) if to_px else round(v / size * SCALE)


_COMPOUND = {"box": ("x", "y", "x", "y"), "pt": ("x", "y"), "circle": ("x", "y", "len")}


def _convert(v: Any, kind: str, frame: Frame, to_px: bool) -> Any:
    if v is None:
        return None
    if kind in _COMPOUND:
        axes = _COMPOUND[kind]
        if not isinstance(v, (list, tuple)) or len(v) != len(axes):
            return v
        return [_scalar(e, a, frame, to_px) for e, a in zip(v, axes)]
    if kind in ("x", "y", "len"):
        if isinstance(v, (list, tuple)):
            return [_scalar(e, kind, frame, to_px) for e in v]
        return _scalar(v, kind, frame, to_px)
    raise ValueError(f"bilinmeyen çerçeve türü: {kind!r}")


# ---------------------------------------------------------------- geçerli çerçeve (araç metinleri için)
_CURRENT: contextvars.ContextVar[Optional[Frame]] = contextvars.ContextVar("coord_frame", default=None)


def current() -> Optional[Frame]:
    return _CURRENT.get()


@contextlib.contextmanager
def use(frame: Optional[Frame]) -> Iterator[None]:
    tok = _CURRENT.set(frame)
    try:
        yield
    finally:
        _CURRENT.reset(tok)


def _fmt(v: Any, kind: str) -> Any:
    f = current()
    if f is None or not f.converted:
        if isinstance(v, (list, tuple)):
            return [int(round(e)) if isinstance(e, float) else e for e in v]
        return int(round(v)) if isinstance(v, float) else v
    return f.to_norm(v, kind)


def fbox(b) -> list:
    return _fmt(list(b), "box")


def fpt(p) -> list:
    return _fmt(list(p), "pt")


def fx(v):
    return _fmt(v, "x")


def fy(v):
    return _fmt(v, "y")


def flen(v):
    return _fmt(v, "len")


def len_unit() -> str:
    """Uzunlukların birimi (metinde sayının arkasına)."""
    f = current()
    return "/1000 of the shorter side" if (f is not None and f.norm) else " px"


def coord_note() -> str:
    """Metindeki koordinatların neye göre olduğu (yalnız norm1000'de bir şey yazar)."""
    f = current()
    return " (coordinates 0-1000 relative to the image)" if (f is not None and f.norm) else ""


# ---------------------------------------------------------------- parametreler: çerçeve -> piksel
def schema_props(schema: dict) -> dict:
    if not schema:
        return {}
    if "properties" in schema:
        return schema.get("properties") or {}
    return {k: v for k, v in schema.items() if isinstance(v, dict)}


def _kind_for(spec: Any, params: dict) -> Optional[str]:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        return (spec.get("map") or {}).get(params.get(spec.get("by")))
    return None


def params_to_pixels(params: dict, schema: dict, frame: Frame) -> dict:
    """Planner'ın çerçevedeki parametrelerini piksele çevirir. İşaretsiz parametreler aynen kalır."""
    if not frame.converted:
        return dict(params)
    out = dict(params)
    for k, spec in schema_props(schema).items():
        if k not in out or "frame" not in spec:
            continue
        kind = _kind_for(spec["frame"], params)
        if kind:
            out[k] = frame.to_px(out[k], kind)
    return out


# ---------------------------------------------------------------- çıktı verisi: piksel -> çerçeve
def _apply(obj: Any, parts: list[str], kind: str, frame: Frame) -> None:
    head, rest = parts[0], parts[1:]
    is_list = head.endswith("[]")
    key = head[:-2] if is_list else head
    if not isinstance(obj, dict) or obj.get(key) is None:
        return
    if is_list:
        lst = obj[key]
        if not isinstance(lst, list):
            return
        if rest:
            for el in lst:
                _apply(el, rest, kind, frame)
        else:
            obj[key] = [frame.to_norm(el, kind) for el in lst]
    elif rest:
        _apply(obj[key], rest, kind, frame)
    else:
        obj[key] = frame.to_norm(obj[key], kind)


def data_view(data: dict, output_frames: dict, frame: Frame) -> dict:
    """Verinin planner'a gösterilecek kopyası: işaretli koordinatlar çerçeveye çevrilir, '_' anahtarları atılır.
    Orijinal `data` değişmez (verifier'lar ham pikselleri okur)."""
    view = copy.deepcopy({k: v for k, v in (data or {}).items() if not k.startswith("_") and k != VIEW_KEY})
    for path, kind in (output_frames or {}).items():
        _apply(view, path.split("."), kind, frame)
    return view


# ---------------------------------------------------------------- planner'a gösterilen araç tanımı
_PX_WORDS = re.compile(r"(?:,\s*|\s+)(?:in\s+)?(?:pixels|px)\b", re.I)
_AXIS_NOTE = {
    "x": "0-1000, relative to the WIDTH of the image the tool runs on",
    "y": "0-1000, relative to the HEIGHT of the image the tool runs on",
    "len": "0-1000, relative to the SHORTER SIDE of the image the tool runs on",
}


def _norm_desc(desc: str, spec: Any) -> str:
    base = _PX_WORDS.sub("", desc or "").strip().rstrip(",;")
    if isinstance(spec, str):
        note = _AXIS_NOTE.get(spec, "0-1000 relative")
    else:
        parts = [f"{v} for {k}" for k, v in (spec.get("map") or {}).items()]
        note = "0-1000 relative to the image the tool runs on (" + "; ".join(parts) + ")"
    return f"{base} ({note})" if base else note


def planner_schema(schema: dict, mode: str) -> dict:
    """'frame' işaretlerini planner'dan gizle; norm1000'de işaretli parametrelerin açıklamasını çerçeveye göre
    yeniden yaz (varsayılan piksel değerleri yanıltmasın diye 'default' atılır)."""
    if not schema:
        return schema
    s = copy.deepcopy(schema)
    props = schema_props(s)
    for spec in props.values():
        fr = spec.pop("frame", None)
        if fr is None or mode != NORM:
            continue
        spec["description"] = _norm_desc(spec.get("description", ""), fr)
        spec.pop("default", None)
    return s


def coord_rule(mode: str) -> str:
    """Planner sistem promptundaki koordinat kuralı."""
    if check_mode(mode) == SEEN:
        return ("Pixel coordinates refer to the image the tool runs on EXACTLY AS YOU SEE IT: the sizes listed below "
                "are the sizes of the images shown to you, so read positions straight off the image you see (origin "
                "top-left, no rescaling); the tools rescale them. Tool outputs report boxes and points in the same "
                "shown-image pixels. Areas (min_area, max_area, object areas) are in full-resolution pixels.")
    if check_mode(mode) == NORM:
        return ("Coordinates are 0-1000 RELATIVE to the image the tool runs on, whatever its pixel size: (0,0) is "
                "the top-left corner and (1000,1000) the bottom-right corner (x along the width, y along the "
                "height; lengths such as radius or padding are relative to the shorter side). Tool outputs report "
                "boxes and points in the same 0-1000 frame. Areas (min_area, max_area, object areas) are in pixels; "
                "image sizes are listed below.")
    return ("Pixel coordinates refer to the image the tool runs on (origin at the top-left). Image sizes are listed "
            "below; the images you see may be downscaled, so convert coordinates to the listed size.")
