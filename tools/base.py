"""Araç taban sınıfı. Yeni araç = tools/ altında bir modülde Tool alt sınıfı.

Örnek:
    class Crop(Tool):
        name = "crop"
        description = "Crop a rectangle (pixel coords of the CURRENT working image)."
        params_schema = {"type": "object",
                         "properties": {"x": {"type": "integer", "minimum": 0}, ...},
                         "required": ["x", "y", "w", "h"]}
        def run(self, image, x, y, w, h):
            return Observation(text=f"cropped to {w}x{h}", image=image[y:y+h, x:x+w])

Kurallar: girdi görseli BGR uint8 np.ndarray; girdiyi yerinde değiştirmeyin;
yeni görsel üretiyorsanız Observation.image'a koyun (bir sonraki adımın
"çalışma görseli" olur). Parametresiz __init__ olmalı (registry otomatik örnekler).
"""
from common.types import Observation, Tool

__all__ = ["Tool", "Observation"]
