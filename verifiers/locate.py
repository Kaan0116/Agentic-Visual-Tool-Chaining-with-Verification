"""Verifier'lar için LLM ile bölge bulma (ayrı, izlenebilir bir çağrı).

Koordinat konvansiyonu (config verifiers.coord_frame; null = agent.coord_frame):
  - pixel: experiments/coord_frames/FINDINGS.md'deki en iyi kol (C). Görsel bilinen bir boyuta küçültülür, model
    O görselin pikselinde kutu verir, ölçekleme kodda yapılır. Haiku 5.5'te büyük görsellerde kullanılabilir
    kırpma %54'tü; o zamanki konvansiyonda %35. Claude için.
  - norm1000: model 0-1000 göreli kutu verir (Qwen3-VL'nin doğal çerçevesi), ölçekleme kodda yapılır.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from common.images import resize_max_side
from tools._frame import NORM, PIXEL, check_mode

SYSTEM = ("You locate regions in images. Reply with ONLY a JSON object: "
          '{"found": true, "x1": <number>, "y1": <number>, "x2": <number>, "y2": <number>} '
          'or {"found": false} if the region is not visible.')

PROMPT = ("Question about this image: {question}\n\n"
          "Return a bounding box around the part of the image that contains the {what} needed to answer the "
          "question. Do not answer the question. Coordinates: pixel coordinates of the image exactly as you "
          "see it, which is {w}x{h} px (origin top-left; x1,y1 = top-left corner, x2,y2 = bottom-right corner).")

PROMPT_NORM = ("Question about this image: {question}\n\n"
               "Return a bounding box around the part of the image that contains the {what} needed to answer the "
               "question. Do not answer the question. Coordinates: 0-1000 relative to the image (0,0 = top-left "
               "corner, 1000,1000 = bottom-right corner; x1,y1 = top-left of the box, x2,y2 = bottom-right).")


def region_frame(frame: Optional[str] = None) -> str:
    """Bölge isteğinin çerçevesi: verilen, yoksa config verifiers.coord_frame, yoksa agent.coord_frame."""
    if frame:
        return check_mode(frame)
    from common.config import load_config
    cfg = load_config()
    v = (cfg.get("verifiers") or {}).get("coord_frame") or (cfg.get("agent") or {}).get("coord_frame")
    return check_mode(v or PIXEL)


def locate_region(llm, image: np.ndarray, question: str, what: str = "text",
                  tag: str = "verifier_locate", frame: Optional[str] = None) -> tuple[Optional[list[int]], dict]:
    """-> (orijinal görsel koordinatında kutu veya None, kanıt sözlüğü). Hata fırlatmaz."""
    H, W = image.shape[:2]
    max_side = int(getattr(llm, "max_image_side", 1568) or 1568)
    sent = resize_max_side(image, max_side)  # wrapper aynı sınırla tekrar küçültmez
    h, w = sent.shape[:2]
    try:
        mode = region_frame(frame)
    except ValueError:
        mode = PIXEL
    info: dict = {"sent_size": [w, h], "tag": tag, "coord_frame": mode}
    prompt = (PROMPT_NORM if mode == NORM else PROMPT).format(question=question, what=what, w=w, h=h)
    try:
        obj, r = llm.chat_json(prompt, images=[sent], system=SYSTEM, max_tokens=2000, tag=tag)
        info.update(raw=obj, cost_usd=r.cost_usd)
    except Exception as e:  # noqa: BLE001 - bölge bulunamazsa verifier diğer okumalarla devam eder
        info["error"] = f"{type(e).__name__}: {e}"
        return None, info
    if not isinstance(obj, dict) or obj.get("found") is False:
        return None, info
    try:
        x1, y1, x2, y2 = (float(obj[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        info["error"] = "box fields missing"
        return None, info
    sx, sy = (W / 1000, H / 1000) if mode == NORM else (W / w, H / h)
    x1, x2 = sorted((x1 * sx, x2 * sx))
    y1, y2 = sorted((y1 * sy, y2 * sy))
    # kenar payı: kutunun %15'i + kısa kenarın %1'i (deneyde payla OCR başarısı belirgin arttı)
    px = 0.15 * (x2 - x1) + 0.01 * min(W, H)
    py = 0.15 * (y2 - y1) + 0.01 * min(W, H)
    box = [int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))]
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        info["error"] = "empty box"
        return None, info
    info["box"] = box
    return box, info
