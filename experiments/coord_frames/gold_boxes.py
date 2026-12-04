"""Koordinat deneyi, adım 1: her görselde yerelleştirme hedefi olacak metin satırlarını seç.

Deney cevabı değil, yer göstermeyi ölçer; bu yüzden hedef, OCR'ın tam çözünürlüklü görselde
GÜVENLE okuduğu bir metin satırıdır (gold kutu = OCR kutusu). Seçim kuralları:
  - güven >= 0.8, normalize metin en az 4 karakter (rakam/harf)
  - görselde benzersiz (başka satırla benzerlik < 0.8), aksi halde model yanlış kopyayı gösterebilir
  - görsel başına en fazla 2 hedef (>1568 px görsellerde 4): yazı yüksekliğine göre en küçükten
    başlayarak eşit aralıklı seçilir (küçük yazı, crop'un en çok işe yaradığı durum)
OCR çıktısı ocr_cache.json'a yazılır; seçim kuralları değişince OCR tekrar çalışmaz.

    python -m experiments.coord_frames.gold_boxes            # -> experiments/coord_frames/gold_boxes.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from common.dataset import load_items
from common.images import load_image
from tools.ocr import run_ocr
from verifiers.base import normalize_answer, text_similarity

OUT = Path(__file__).with_name("gold_boxes.json")
CACHE = Path(__file__).with_name("ocr_cache.json")
_ALNUM = re.compile(r"\w", re.U)


def candidates(lines: list[dict]) -> list[dict]:
    good = [l for l in lines if l["conf"] >= 0.8 and len(_ALNUM.findall(normalize_answer(l["text"]))) >= 4]
    uniq = []
    for l in good:
        if not any(o is not l and text_similarity(o["text"], l["text"]) >= 0.8 for o in lines):
            uniq.append(l)
    return uniq


def pick(cands: list[dict], k: int = 2) -> list[dict]:
    """Yüksekliğe göre sırala; en küçükten başlayıp listenin ilk yarısından eşit aralıklı k tane al."""
    by_h = sorted(cands, key=lambda l: (l["bbox"][3] - l["bbox"][1], l["bbox"][0]))
    if len(by_h) <= k:
        return by_h
    pool = by_h[: max(k, (len(by_h) + 1) // 2)]
    idx = sorted({round(i * (len(pool) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [pool[i] for i in idx]


REPO = Path(__file__).resolve().parents[2]


def _rel(path: str) -> str:
    """Depo köküne göre göreli yol: JSON başka makinede / başka çalışma kopyasında da çalışsın."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["ocr", "chart"])
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--per-large-image", type=int, default=4)
    args = ap.parse_args()
    items = load_items(categories=args.categories)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    out, t0 = [], time.time()
    for k, it in enumerate(items, 1):
        if it.id not in cache:
            img = load_image(it.image_path)
            cache[it.id] = {"size": [img.shape[1], img.shape[0]], "lines": run_ocr(img, min_conf=0.3)}
        w, h = cache[it.id]["size"]
        per = args.per_large_image if max(w, h) > 1568 else args.per_image
        chosen = pick(candidates(cache[it.id]["lines"]), per)
        for j, l in enumerate(chosen):
            out.append({"id": f"{it.id}#{j}", "item_id": it.id, "category": it.category,
                        "image_path": _rel(it.image_path), "size": [w, h], "target_text": l["text"],
                        "conf": l["conf"], "gold_box": l["bbox"],
                        "text_height": l["bbox"][3] - l["bbox"][1]})
        print(f"[{k}/{len(items)}] {it.id} {w}x{h}: {[l['text'] for l in chosen]}", flush=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    big = [r for r in out if max(r["size"]) > 1568]
    print(f"done in {time.time() - t0:.0f}s: {len(out)} targets from {len({r['item_id'] for r in out})} images; "
          f"{len(big)} targets on {len({r['item_id'] for r in big})} images > 1568px")


if __name__ == "__main__":
    main()
