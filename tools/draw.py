"""Görsel işaretleme: draw (çizgi, kılavuz çizgi, dikdörtgen, daire, nokta)."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from common.types import Observation, Tool
from tools._cv import COLORS, as_bgr, enum, line_thickness, num, put_label
from tools._frame import coord_note, flen, fpt, fx, fy, len_unit


class Draw(Tool):
    name = "draw"
    description = ("Draw marks on the image to reason visually. 'hline'/'vline': full-width horizontal / full-height "
                   "vertical guide lines at the given pixel positions (e.g. from a bar top to the y-axis to read its "
                   "value, or to compare heights); 'line' from (x1,y1) to (x2,y2); 'rect' box (x1,y1,x2,y2); "
                   "'circle' at (x1,y1) with radius; 'point' dot at (x1,y1). Guide lines are labelled with their "
                   "pixel position.")
    description_norm1000 = ("Draw marks on the image to reason visually. 'hline'/'vline': full-width horizontal / "
                            "full-height vertical guide lines at the given positions (0-1000 relative; e.g. from a bar "
                            "top to the y-axis to read its value, or to compare heights); 'line' from (x1,y1) to "
                            "(x2,y2); 'rect' box (x1,y1,x2,y2); 'circle' at (x1,y1) with radius; 'point' dot at "
                            "(x1,y1). All coordinates are 0-1000 relative to the image; guide lines are labelled "
                            "with their 0-1000 position.")
    output_frames = {"y": "y", "x": "x", "box": "box", "center": "pt", "radius": "len"}
    params_schema = {
        "type": "object",
        "properties": {
            "shape": enum("what to draw", ["hline", "vline", "line", "rect", "circle", "point"], "hline"),
            "positions": {"type": "array", "items": {"type": "number"},
                          "description": "hline: y values; vline: x values (several guide lines at once), pixels",
                          "frame": {"by": "shape", "map": {"hline": "y", "vline": "x"}}},
            "x1": num("x of start / top-left / center, pixels", frame="x"),
            "y1": num("y of start / top-left / center, pixels", frame="y"),
            "x2": num("x of end / bottom-right, pixels", frame="x"),
            "y2": num("y of end / bottom-right, pixels", frame="y"),
            "radius": num("circle radius in pixels", 1, 10000, 10, frame="len"),
            "color": enum("color", ["red", "green", "blue", "yellow", "cyan", "magenta", "orange", "black",
                                    "white"], "red"),
            "thickness": num("line thickness in pixels (0 = auto)", 0, 50, 0, integer=True),
            "label": {"type": "string", "description": "optional text label next to the mark"},
        },
        "required": ["shape"],
    }

    def run(self, image: np.ndarray, shape: str = "hline", positions: Optional[list] = None,
            x1: Optional[float] = None, y1: Optional[float] = None, x2: Optional[float] = None,
            y2: Optional[float] = None, radius: float = 10, color: str = "red", thickness: int = 0,
            label: Optional[str] = None) -> Observation:
        out = as_bgr(image).copy()
        h, w = out.shape[:2]
        col = COLORS.get(color, COLORS["red"])
        t = int(thickness) or line_thickness(out)

        def need(**kw):
            missing = [k for k, v in kw.items() if v is None]
            if missing:
                raise ValueError(f"shape '{shape}' needs parameters: {', '.join(missing)}")

        drawn: list = []
        data: dict = {"shape": shape}
        if shape in ("hline", "vline"):
            pos = list(positions or [])
            single = y1 if shape == "hline" else x1
            if single is not None:
                pos.append(single)
            if not pos:
                raise ValueError(f"'{shape}' needs 'positions' (list) or {'y1' if shape == 'hline' else 'x1'}")
            for p in pos:
                p = int(round(float(p)))
                if shape == "hline":
                    p = min(max(p, 0), h - 1)
                    cv2.line(out, (0, p), (w - 1, p), col, t)
                    put_label(out, label or f"y={fy(p)}", (4, p - 3), col)
                else:
                    p = min(max(p, 0), w - 1)
                    cv2.line(out, (p, 0), (p, h - 1), col, t)
                    put_label(out, label or f"x={fx(p)}", (p + 3, 16), col)
                drawn.append(p)
            axis = "y" if shape == "hline" else "x"
            data[axis] = list(drawn)
            shown = fy(drawn) if shape == "hline" else fx(drawn)
            text = f"Drew {len(drawn)} {'horizontal' if shape == 'hline' else 'vertical'} guide line(s) at " \
                   f"{axis}={shown}{coord_note()}."
        elif shape in ("line", "rect"):
            need(x1=x1, y1=y1, x2=x2, y2=y2)
            p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
            (cv2.line if shape == "line" else cv2.rectangle)(out, p1, p2, col, t)
            if label:
                put_label(out, label, (p1[0], p1[1] - 4), col)
            drawn = [*p1, *p2]
            data["box"] = list(drawn)
            text = f"Drew {shape} from {fpt(p1)} to {fpt(p2)}{coord_note()}."
        else:  # circle / point
            need(x1=x1, y1=y1)
            c = (int(round(x1)), int(round(y1)))
            r = int(round(radius)) if shape == "circle" else max(3, t * 2)
            cv2.circle(out, c, r, col, t if shape == "circle" else -1)
            if label:
                put_label(out, label, (c[0] + r + 2, c[1]), col)
            drawn = [*c, r]
            data["center"], data["radius"] = list(c), r
            text = (f"Drew {shape} at {fpt(c)}{coord_note()}"
                    + (f" with radius {flen(r)}{len_unit()}." if shape == "circle" else "."))
        return Observation(text=text, image=out, data=data)
