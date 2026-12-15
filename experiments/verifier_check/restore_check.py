"""verifiers/restore.py teşhisinin dev bölmesinde dökümü (LLM çağrısı yok).

Her görsel için uygulanan onarım adımlarını ve kanıtı yazar. Karşılaştırma için VTC-Bench referans araç
zincirindeki Rotate/Flip/Denoise/Adjust Brightness adımları da gösterilir (YALNIZCA tanı: bu bilgi verifier'a
gitmez, eşik kodu onu görmez).

    python -m experiments.verifier_check.restore_check --split dev [--category ocr] [--save DIR]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from common.dataset import load_items
from common.images import load_image
from common.splits import load_split
from verifiers.restore import restore

DIAG = ("Rotate", "Flip", "Denoise", "Adjust Brightness", "Blur")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev"], help="yalnızca dev: test bölmesine dokunulmaz")
    ap.add_argument("--category", default=None)
    ap.add_argument("--save", default=None, help="onarılmış görselleri bu klasöre yaz (göz kontrolü)")
    args = ap.parse_args(argv)
    items = load_items(ids=load_split(args.split))
    out = Path(args.save) if args.save else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for it in items:
        if args.category and it.category != args.category:
            continue
        img = load_image(it.image_path)
        t = time.perf_counter()
        r = restore(img, orientation=it.category != "counting")
        o = r.info.get("orientation") or {}
        ref = [g for g in (it.meta.get("gt_toolchain") or []) if g in DIAG]
        print(f"{it.id:12s} {r.describe():38s} lv={r.info['levels']} nz={r.info['noise']} "
              f"rec={o.get('rec')}/{o.get('rec_mirrored')} votes={o.get('votes')} m={o.get('votes_mirrored')} "
              f"ref={ref} {time.perf_counter() - t:.1f}s", flush=True)
        if out is not None and r.changed:
            import cv2
            cv2.imwrite(str(out / f"{it.id}.jpg"), r.image)


if __name__ == "__main__":
    main()
