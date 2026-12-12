"""Koordinat deneyi, adım 2: dört koordinat konvansiyonunu aynı yerelleştirme görevinde karşılaştır.

Görev: modele görseldeki bir metin satırı verilir ("Find the text 'Total Fat 0g'") ve sıkı bir kutu
istenir. Hedefler gold_boxes.py'nin OCR ile güvenle okuduğu satırlardır. Soruyu cevaplamak gerekmez,
yalnızca yer gösterme ölçülür; koordinat konvansiyonunun etkisi buradan ayrışır.

Kollar (arm):
  A  görsel <=1568 px gider, model ORİJİNAL görselin piksellerini verir (bugünkü sistem)
  B  görsel <=1568 px gider, model 0-1000 normalize koordinat verir
  C  görsel <=1568 px gider, model GÖRDÜĞÜ görselin piksellerini verir, kod ölçekler
  D  görsel <=2576 px / 3.75 MP gider (Opus 4.7+ sınırı), model orijinal pikselleri verir
  B, ajandaki agent.coord_frame=norm1000 ile aynı konvansiyondur (Qwen3-VL'nin doğal çerçevesi).

Metrikler (hepsi orijinal görsel koordinatında):
  crop_ok   gold kutunun >= %90'ı tahmin kutusunda VE tahmin alanı <= 10x gold alanı  <- asıl ölçüt
            (kırpma işe yarar: metni içerir ve büyütmeye yetecek kadar dar)
  ocr_hit   tahmin kutusu payla kırpılıp OCR'lanınca metin okunuyor mu. OCR kendi başına gürültülü
            (gold kutunun kendisi bile hedeflerin ~%20'sinde okunamıyor), bu yüzden yalnızca gold
            kutusu okunabilen hedeflerde sayılır (ocr_control=True)
  cover     gold kutunun tahmin kutusu içinde kalan oranı
  iou       kesişim / birleşim
  center    merkez hatası, görsel köşegeninin %'si olarak

    python -m experiments.coord_frames.run --dry-run              # maliyet tahmini, çağrı yok
    python -m experiments.coord_frames.run --provider mock         # boru hattı testi, çağrı yok
    python -m experiments.coord_frames.run --run-id v1             # gerçek koşu (API anahtarı gerekir)

Yerel Qwen (Ollama; ajanla aynı 1024 px görsel sınırı, D kolu Qwen'de anlamsız olduğu için çıkarılır):
    python -m experiments.coord_frames.run --config configs/kaggle.yaml --provider ollama \
        --model qwen3-vl:8b-instruct --max-side 1024 --arms A B C --workers 1 --run-id qwen_v1
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common.config import load_config
from common.images import load_image
from common.llm import LLM
from tools.ocr import join_lines, run_ocr
from verifiers.base import normalize_answer, text_similarity

HERE = Path(__file__).parent
REPO = HERE.parents[1]


def resolve_image(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p
ARMS = ["A", "B", "C", "D"]

SYSTEM = ("You locate text in images. Reply with ONLY a JSON object "
          '{"x1": <number>, "y1": <number>, "x2": <number>, "y2": <number>} and nothing else.')

FRAME_TEXT = {
    "A": ("Coordinates: pixel coordinates of the ORIGINAL image, which is {W}x{H} px (origin top-left). "
          "The image you see may be downscaled; convert your coordinates to the original size."),
    "B": ("Coordinates: normalized to 0-1000 on both axes (x = 0 left edge, 1000 right edge; "
          "y = 0 top edge, 1000 bottom edge), independent of the image size."),
    "C": "Coordinates: pixel coordinates of the image exactly as you see it, which is {w}x{h} px (origin top-left).",
    # D: görsel 2576 px / 3.75 MP sınırına kadar küçültülmeden gönderilir ve model orijinal pikselde konuşur.
    # Sınırı aşan görsellerde (deneydeki 22 büyük görselin 8'i) gönderilen görsel yine küçülür, ama istem
    # orijinal boyutu söyler: o görsellerde D fiilen "daha büyük görselle A" olur (bkz. FINDINGS.md).
    "D": "Coordinates: pixel coordinates of the image, which is {W}x{H} px (origin top-left).",
}

PROMPT = ('Find the text "{target}" in the image and return a tight bounding box around it '
          "(x1,y1 = top-left corner, x2,y2 = bottom-right corner). If it appears more than once, pick the most "
          "prominent occurrence.\n{frame}")


def fit(img: np.ndarray, max_side: int, max_pixels: float) -> np.ndarray:
    """Uzun kenar <= max_side VE alan <= max_pixels olacak şekilde küçült (büyütme yok)."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w), (max_pixels / (h * w)) ** 0.5)
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


SENT_LIMITS = {"A": (1568, float("inf")), "B": (1568, float("inf")), "C": (1568, float("inf")),
               "D": (2576, 3.75e6)}
BIG_SIDE = [1568]  # "büyük görsel" eşiği = A/B/C kollarının gönderim sınırı (--max-side ile değişir)


def to_original(arm: str, box: dict, W: int, H: int, w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
    if arm == "B":
        x1, x2, y1, y2 = x1 * W / 1000, x2 * W / 1000, y1 * H / 1000, y2 * H / 1000
    elif arm == "C":
        x1, x2, y1, y2 = x1 * W / w, x2 * W / w, y1 * H / h, y2 * H / h
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def box_metrics(pred, gold, W, H) -> dict:
    ix = max(0.0, min(pred[2], gold[2]) - max(pred[0], gold[0]))
    iy = max(0.0, min(pred[3], gold[3]) - max(pred[1], gold[1]))
    inter = ix * iy
    ap = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    ag = (gold[2] - gold[0]) * (gold[3] - gold[1])
    pc = ((pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2)
    gc = ((gold[0] + gold[2]) / 2, (gold[1] + gold[3]) / 2)
    return {"iou": inter / (ap + ag - inter) if ap + ag - inter > 0 else 0.0,
            "cover": inter / ag if ag else 0.0,
            "center": 100 * float(np.hypot(pc[0] - gc[0], pc[1] - gc[1])) / float(np.hypot(W, H)),
            "area_ratio": ap / ag if ag else 0.0}


def ocr_hit(img: np.ndarray, pred, target: str) -> bool:
    """Tahmin kutusunu payla kırp, OCR'la; hedef metin okunuyor mu? Pay: kutunun %30'u, en az 1.5 yazı
    yüksekliği ve 16 px (dedektör kenara yapışık yazıyı kaçırıyor)."""
    H, W = img.shape[:2]
    bw, bh = pred[2] - pred[0], pred[3] - pred[1]
    m = max(0.0, min(bw, bh))
    px, py = max(0.3 * bw, 1.5 * m, 16), max(0.3 * bh, 1.5 * m, 16)
    x1, y1 = int(max(0, pred[0] - px)), int(max(0, pred[1] - py))
    x2, y2 = int(min(W, pred[2] + px)), int(min(H, pred[3] + py))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return False
    lines = run_ocr(img[y1:y2, x1:x2], min_conf=0.3)
    t = normalize_answer(target).replace(" ", "")
    txt = normalize_answer(join_lines(lines)).replace(" ", "").replace("\n", "")
    if t and t in txt:
        return True
    return any(text_similarity(l["text"], target) >= 0.8 for l in lines)


def select(records: list[dict], n_small: int, seed: int) -> list[dict]:
    """Tüm büyük (>1568) item'lar + kontrol grubu olarak n_small küçük item."""
    found = [r for r in records if r["gold_box"]]
    big = [r for r in found if max(r["size"]) > BIG_SIDE[0]]
    small = [r for r in found if max(r["size"]) <= BIG_SIDE[0]]
    random.Random(seed).shuffle(small)
    return big + small[:n_small]


def estimate(records: list[dict], cfg: dict) -> tuple[int, float]:
    """Kaba maliyet: görsel token ~ w*h/750, + ~250 metin girdisi, ~600 çıktı (düşünme dahil)."""
    model = cfg["llm"]["model"]
    p = (cfg.get("pricing") or {}).get(model, {})
    calls, cost = 0, 0.0
    for r in records:
        W, H = r["size"]
        for arm in ARMS:
            ms, mp = SENT_LIMITS[arm]
            s = min(1.0, ms / max(W, H), (mp / (W * H)) ** 0.5)
            tin = (W * s) * (H * s) / 750 + 250
            cost += (tin * p.get("input_per_mtok", 0) + 600 * p.get("output_per_mtok", 0)) / 1e6
            calls += 1
    return calls, cost


def crop_ok(m: dict) -> bool:
    return m.get("cover", 0.0) >= 0.9 and 0 < m.get("area_ratio", 0.0) <= 10


def run_one(llm_by_arm: dict, rec: dict, arm: str, img: np.ndarray) -> dict:
    W, H = rec["size"]
    sent = fit(img, *SENT_LIMITS[arm])
    h, w = sent.shape[:2]
    prompt = PROMPT.format(target=rec["target_text"], frame=FRAME_TEXT[arm].format(W=W, H=H, w=w, h=h))
    out = {"id": rec["id"], "arm": arm, "size": [W, H], "sent": [w, h], "big": max(W, H) > BIG_SIDE[0],
           "ocr_control": rec["ocr_control"]}
    try:
        obj, r = llm_by_arm[arm].chat_json(prompt, images=[sent], system=SYSTEM, max_tokens=4000,
                                           tag=f"coord_{arm}")
        out.update(cost=r.cost_usd, in_tok=r.input_tokens, out_tok=r.output_tokens, raw=obj)
        pred = to_original(arm, obj, W, H, w, h)
    except Exception as e:  # noqa: BLE001 - bozuk çıktı da bir sonuç: başarısız sayılır
        out.update(error=f"{type(e).__name__}: {e}", ocr_hit=False, crop_ok=False, cover=0.0, iou=0.0,
                   center=None)
        return out
    out["pred"] = [round(v, 1) for v in pred]
    out.update(box_metrics(pred, rec["gold_box"], W, H))
    out["crop_ok"] = crop_ok(out)
    out["ocr_hit"] = ocr_hit(img, pred, rec["target_text"]) if rec["ocr_control"] else None
    return out


def summarize(rows: list[dict]) -> str:
    lines = ["| Arm | Subset | n | Usable crop | OCR hit (controlled) | Median IoU | Median center error (% diag) "
             "| Errors | Cost |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for name, keep in ((f"large (>{BIG_SIDE[0]} px)", True), (f"small (<={BIG_SIDE[0]} px)", False)):
            rs = [r for r in rows if r["arm"] == arm and r["big"] == keep]
            if not rs:
                continue
            ok = [r for r in rs if "error" not in r]
            med = lambda k: statistics.median([r[k] for r in ok]) if ok else float("nan")  # noqa: E731
            ctl = [r for r in rs if r["ocr_control"]]
            pct = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"  # noqa: E731
            lines.append(
                f"| {arm} | {name} | {len(rs)} | {pct(sum(r['crop_ok'] for r in rs), len(rs))} | "
                f"{pct(sum(bool(r['ocr_hit']) for r in ctl), len(ctl))} | {med('iou'):.2f} | {med('center'):.2f} | "
                f"{len(rs) - len(ok)} | ${sum(r.get('cost', 0) for r in rs):.3f} |")
    return "\n".join(lines)


def frame_check(rows: list[dict]) -> str:
    """API görseli bizim gönderdiğimizden daha da küçülttü mü? Görsel token ~ w*h/750 olduğundan,
    aynı metin prompt'u varken input token sayısı gönderilen alanla orantılı olmalı. Kol başına
    medyan (input token / gönderilen megapiksel) çok düşükse model görseli küçültülmüş görüyor
    demektir ve C/D kollarının "görülen çerçeve" varsayımı geçersizdir."""
    lines = ["| Arm | Subset | Median sent size | Median input tokens | Expected (~w*h/750 + text) |",
             "|---|---|---|---:|---:|"]
    for arm in ARMS:
        for name, keep in (("large", True), ("small", False)):
            rs = [r for r in rows if r["arm"] == arm and r["big"] == keep and r.get("in_tok")]
            if not rs:
                continue
            rs.sort(key=lambda r: r["sent"][0] * r["sent"][1])
            m = rs[len(rs) // 2]
            exp = m["sent"][0] * m["sent"][1] / 750
            lines.append(f"| {arm} | {name} | {m['sent'][0]}x{m['sent'][1]} | {m['in_tok']} | ~{exp:.0f} + text |")
    return "Image-size check (did the API shrink images further?)\n\n" + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--config", default=None, help="ör. configs/kaggle.yaml (Ollama ayarları)")
    ap.add_argument("--max-side", type=int, default=None,
                    help="A/B/C kollarının görsel sınırı (Claude: 1568; ajanın Qwen ayarı: 1024)")
    ap.add_argument("--provider", default=None, help="config.yaml'daki sağlayıcıyı ez (ör. mock)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-small", type=int, default=15, help="kontrol grubu: <=1568 px item sayısı")
    ap.add_argument("--limit", type=int, default=0, help="toplam item sınırı (deneme için)")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-cost", type=float, default=5.0,
                    help="tahmini maliyet bunu (USD) aşarsa başlamadan dur; sınırsız için 0")
    # Açık modeller / OpenAI-uyumlu uç noktalar (OpenRouter, vLLM, Together, Gemini OpenAI API, ...)
    ap.add_argument("--base-url", default=None, help="openai sağlayıcısı için uç nokta, ör. https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default=None, help="anahtarın okunacağı ortam değişkeni, ör. OPENROUTER_API_KEY")
    ap.add_argument("--price-in", type=float, default=None, help="USD / 1M input token (config'de fiyatı olmayan model)")
    ap.add_argument("--price-out", type=float, default=None, help="USD / 1M output token")
    ap.add_argument("--d-max-side", type=int, default=None,
                    help="D kolunun görsel sınırı (varsayılan Claude Opus 4.7+: 2576). Modelin kendi sınırını verin")
    ap.add_argument("--d-max-pixels", type=float, default=None, help="D kolunun alan sınırı (varsayılan 3.75e6)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_side:
        for a in ("A", "B", "C"):
            SENT_LIMITS[a] = (args.max_side, float("inf"))
        BIG_SIDE[0] = args.max_side
    if args.provider:
        cfg["llm"]["provider"] = args.provider
    if args.model:
        cfg["llm"]["model"] = args.model
    if args.base_url or args.api_key_env:
        o = cfg["llm"].setdefault("openai", {}) or {}
        cfg["llm"]["openai"] = o
        if args.base_url:
            o["base_url"] = args.base_url
        if args.api_key_env:
            o["api_key_env"] = args.api_key_env
    if args.price_in is not None or args.price_out is not None:
        cfg.setdefault("pricing", {})[cfg["llm"]["model"]] = {"input_per_mtok": args.price_in or 0.0,
                                                              "output_per_mtok": args.price_out or 0.0}
    if args.d_max_side or args.d_max_pixels:
        d_side, d_px = SENT_LIMITS["D"]
        SENT_LIMITS["D"] = (args.d_max_side or d_side, args.d_max_pixels or d_px)
    records = select(json.loads((HERE / "gold_boxes.json").read_text(encoding="utf-8")), args.n_small, args.seed)
    if args.limit:
        records = records[: args.limit]
    calls, cost = estimate(records, cfg)
    n_big = sum(max(r["size"]) > BIG_SIDE[0] for r in records)
    print(f"{len(records)} items ({n_big} large, {len(records) - n_big} small) x {len(args.arms)} arms = "
          f"{len(records) * len(args.arms)} calls | model={cfg['llm']['provider']}/{cfg['llm']['model']} | "
          f"estimated cost ~${cost * len(args.arms) / len(ARMS):.2f}")
    if args.dry_run:
        return
    if args.max_cost and cost * len(args.arms) / len(ARMS) > args.max_cost:
        raise SystemExit(f"estimated cost exceeds --max-cost {args.max_cost}; raise it to run anyway")

    llm_by_arm = {}
    for arm in args.arms:
        c = json.loads(json.dumps(cfg))
        c["llm"]["max_image_side"] = SENT_LIMITS[arm][0]  # fit() zaten küçülttü; wrapper tekrar küçültmesin
        if c["llm"]["provider"] == "mock":
            llm_by_arm[arm] = LLM(c, mock_responder=lambda s, p, n: '{"x1": 10, "y1": 10, "x2": 200, "y2": 80}')
        else:
            llm_by_arm[arm] = LLM(c)

    out_dir = HERE / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    # Aynı --run-id ile yeniden başlatma: bitmiş (hedef, kol) çiftleri atlanır, satırlar iki kez sayılmaz
    rows = [json.loads(l) for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()]         if res_path.exists() else []
    done = {(r["id"], r["arm"]) for r in rows}
    if done:
        print(f"resuming {args.run_id}: {len(done)} results already done", flush=True)
    for k, rec in enumerate(records, 1):
        arms = [a for a in args.arms if (rec["id"], a) not in done]
        if not arms:
            continue
        img = load_image(str(resolve_image(rec["image_path"])))
        rec["ocr_control"] = ocr_hit(img, rec["gold_box"], rec["target_text"])  # gold kutu okunabiliyor mu
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(lambda a: run_one(llm_by_arm, rec, a, img), arms))
        rows.extend(res)
        print(f"[{k}/{len(records)}] {rec['id']} {rec['size'][0]}x{rec['size'][1]} "
              + " ".join(f"{r['arm']}:{'ok' if r['crop_ok'] else 'miss'}" for r in res), flush=True)
        with open(res_path, "a", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table = summarize(rows) + "\n\n" + frame_check(rows)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
