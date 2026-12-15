"""Kendi görselinle tek soru: herhangi bir görsel + serbest soru -> ajan cevabı.

Örnekler:
  python -m agent.ask fis.jpg "How much did it cost in total?"
  python -m agent.ask foto.jpg "How many birds are in the picture?" --options "A=12,B=15,C=18"
  python -m agent.ask grafik.png "What is the value of the red bar?" --category chart --config configs/claude_small.yaml
  python -m agent.ask foto.jpg "What color is the car?" --json --save-trace runs/ask_demo

Kategori (--category): ocr | counting | chart verifier'ı (ve config'te varsa araç setini) seçer; general =
verifier yok, tüm araçlar. auto (varsayılan) = sorudan kural tabanlı yönlendirme (route_category); kurallar
karar veremezse tek bir metin-yalnız LLM çağrısı (--no-llm-router ile kapatılır; o zaman general).

Çıkış kodu: 0 = cevap üretildi, 1 = çalışma hatası (LLM hatası, cevap yok), 2 = girdi hatası (dosya, biçim,
boş soru, hatalı şık). --json ile hata da JSON olarak stdout'a yazılır ({"ok": false, "error": {...}}).

Programdan kullanım:
  from agent.ask import ask
  r = ask("foto.jpg", "How many eggs are in the tray?")       # -> AskResult
  print(r.answer, r.route.category, r.result.stopped_by)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from common.types import Item, Result, Step

log = logging.getLogger(__name__)

CATEGORIES = ("ocr", "counting", "chart")  # verifier'ı olan kategoriler
GENERAL = "general"  # verifier yok, tüm araçlar
AUTO = "auto"
CATEGORY_CHOICES = (AUTO, *CATEGORIES, GENERAL)

EXIT_OK, EXIT_RUNTIME, EXIT_INPUT = 0, 1, 2


class InputError(ValueError):
    """Kullanıcı girdisi hatası (dosya yok, biçim desteklenmiyor, soru boş...). code: makine-okur etiket."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ====================================================================== kategori yönlendirme
# Kural = (kategori, ağırlık, ad, regex). Bir kural en fazla bir kez sayılır; kategori puanı = eşleşen kuralların
# ağırlık toplamı. Kurallar soru METNİNE bakar (şıklara değil). Dev bölmesi soruları üzerinde ölçüldü
# (measure_router); kurallar o sorulara bakılarak yazıldığı için ölçüm örneklem-içidir (iyimser).
_TIME_UNITS = (r"(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|times|percent|dollars?|euros?|"
               r"lira|km|kilometers?|miles?|meters?|kg|grams?|calories|gün|ay|yıl|saat|dakika)")
_RULES: tuple[tuple[str, int, str, str], ...] = (
    # --- chart: grafik sözcükleri baskındır ("count the red data points in the chart" bir grafik sorusudur)
    ("chart", 5, "chart-word",
     r"\b(?:charts?|graphs?|plots?|histograms?|axis|axes|legend|gantt|heatmap|sectors?|data\s+points?|"
     r"trend(?:\s*line)?|[xy]\s*-?\s*(?:value|axis|coordinate)s?|(?:bar|pie|line)\s+(?:chart|graph)s?|"
     r"scatter\s*(?:plot|chart)s?|grafi[kğ]\w*|eksen\w*)\b"),
    ("chart", 2, "stat-word",
     r"\b(?:proportions?|percentages?|ratio|probabilit(?:y|ies)|median|average|oran[ıi]?\w*|yüzde\w*|"
     r"ortalama\w*)\b"),
    ("chart", 1, "calc-word", r"\b(?:calculate|compute|estimate|hesapla\w*)\b"),
    ("chart", 1, "year", r"\b(?:19|20)\d\d\b"),
    ("chart", 1, "bar", r"\bbars?\b"),
    # --- counting: "count" fiili (isim değil: "calorie count", "counting from the top" sayma sorusu değildir)
    ("counting", 3, "count-verb",
     r"(?:^|[.!?:,]\s*|\b(?:please|and|then|carefully|to|just)\s+)count\b(?!\s+from)|"
     r"\bcount\s+(?:the|all|up|how|each|every|total)\b|\bkaç\s+(?:tane|adet)\b|\bsay(?:ın|ınız)?\s*[.!]?\s*$"),
    ("counting", 2, "how-many", r"\bhow\s+many\b(?!\s+" + _TIME_UNITS + r"\b)"),
    ("counting", 2, "total-number", r"\btotal\s+number\b"),
    ("counting", 1, "number-of", r"\bnumber\s+of\b(?!\s+" + _TIME_UNITS + r"\b)"),
    # --- ocr: cevap görselde yazılı metin/sayı
    ("ocr", 3, "text-word",
     r"\b(?:written|text|reads?|recogni[sz]e|transcribe|spell(?:ed|ing)?|ocr|license\s+plates?|"
     r"plate\s+numbers?|says?|yaz(?:ıyor|an|ılı|ı|ıyı)\w*|oku\w*|plaka\w*|metin\w*|metn\w*)\b"),
    ("ocr", 2, "document-word",
     r"\b(?:receipts?|invoices?|certificates?|forms?|documents?|labels?|signs?|banners?|posters?|menus?|"
     r"tickets?|screenshots?|subtitles?|captions?|fiş\w*|fatura\w*|tabela\w*|etiket\w*|belge\w*)\b"),
    ("ocr", 2, "field-word",
     r"\b(?:phone|telephone|number\s+should\s+i\s+call|address|e-?mail|price|cost|date|serial|name\s+of|"
     r"who\s+is|how\s+much|expir\w+|valid\w*|fiyat\w*|tarih\w*|tutar\w*|adres\w*)\b"),
    ("ocr", 2, "identify-number",
     r"\b(?:identify|recogni[sz]e|find|read)\s+(?:a|the|this|that)\s+(?:number|word|code|text)\b"),
)
_COMPILED = tuple((c, w, n, re.compile(rx, re.I)) for c, w, n, rx in _RULES)
MIN_SCORE, MIN_MARGIN = 2, 1  # karar: en yüksek puan >= MIN_SCORE ve ikinciden en az MIN_MARGIN fazla

ROUTER_SYSTEM = "You route questions about images to the right specialist. Reply with one JSON object only."
ROUTER_PROMPT = """A user asks a question about an image. You cannot see the image. Decide which kind of task it is:
- "ocr": the answer is text or a number that is printed or written in the image (documents, receipts, signs, labels, license plates, screens, packaging).
- "counting": the answer is how many physical objects, people or animals are visible in a photo.
- "chart": the answer is read or computed from a chart, graph, plot or diagram of data (bar, pie, line, scatter, Gantt, box plot, radar).
- "general": anything else (colors, actions, descriptions, spatial relations, identification), or it cannot be told from the question.

Question: {{question}}
{{options}}
Output ONLY one JSON object: {"category": "ocr" or "counting" or "chart" or "general"}"""


@dataclass
class Route:
    category: str  # ocr | counting | chart | general
    source: str  # "user" | "rule" | "llm" | "default"
    reason: str = ""
    scores: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    n_calls: int = 0

    def label(self) -> str:
        return f"{self.category} ({self.source}{': ' + self.reason if self.reason else ''})"


def rule_scores(question: str) -> tuple[dict, list[str]]:
    """-> ({kategori: puan}, eşleşen kural adları)."""
    scores = {c: 0 for c in CATEGORIES}
    fired = []
    for cat, w, name, rx in _COMPILED:
        if rx.search(question or ""):
            scores[cat] += w
            fired.append(f"{cat}:{name}")
    return scores, fired


def route_by_rules(question: str) -> Optional[Route]:
    """Kurallar net karar verirse Route, veremezse None (belirsiz)."""
    scores, fired = rule_scores(question)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (top, s1), (_, s2) = ranked[0], ranked[1]
    if s1 >= MIN_SCORE and s1 - s2 >= MIN_MARGIN:
        return Route(top, "rule", ", ".join(f.split(":", 1)[1] for f in fired if f.startswith(top + ":")), scores)
    return None


def route_by_llm(question: str, options: Optional[dict], llm) -> Optional[str]:
    """Tek metin-yalnız çağrı (önbellekli, tag=router). Geçersiz cevap/hata -> None."""
    from common.llm import JSONParseError, LLMError
    opts = ("Options: " + "; ".join(f"{k}. {v}" for k, v in options.items())) if options else ""
    prompt = ROUTER_PROMPT.replace("{{question}}", question.strip()).replace("{{options}}", opts)
    try:
        obj, _ = llm.chat_json(prompt, system=ROUTER_SYSTEM, retries=1, max_tokens=None, tag="router")
    except (LLMError, JSONParseError) as e:
        log.warning("yönlendirme çağrısı başarısız (%s); 'general' kullanılacak", e)
        return None
    cat = str(obj.get("category", "")).strip().lower()
    return cat if cat in (*CATEGORIES, GENERAL) else None


def route_category(question: str, options: Optional[dict] = None, category: str = AUTO, llm=None) -> Route:
    """Kategori kararı. category != auto -> kullanıcının seçimi. auto: kurallar; belirsizse ve `llm` verildiyse
    tek metin çağrısı; o da yoksa/başarısızsa general (yanlış verifier'dan iyidir: general = verifier'sız)."""
    category = (category or AUTO).strip().lower()
    if category != AUTO:
        if category not in CATEGORY_CHOICES:
            raise InputError("bad_category", f"Geçersiz kategori {category!r}; seçenekler: {', '.join(CATEGORY_CHOICES)}")
        return Route(category, "user")
    r = route_by_rules(question)
    if r is not None:
        return r
    scores, _ = rule_scores(question)
    if llm is not None:
        from common.llm import track_usage
        with track_usage() as u:
            cat = route_by_llm(question, options, llm)
        if cat:
            return Route(cat, "llm", "kurallar belirsiz", scores, u.cost_usd, u.n_calls)
        return Route(GENERAL, "default", "kurallar belirsiz, LLM yönlendirmesi başarısız", scores, u.cost_usd, u.n_calls)
    return Route(GENERAL, "default", "kurallar belirsiz", scores)


def router_llm(config: dict):
    """Yönlendirme çağrısı için LLM: varsa verifiers.text_model (yerel kurulumda metin modeli), yoksa llm.model."""
    from common.llm import LLM
    cfg = copy.deepcopy(config)
    text_model = (cfg.get("verifiers") or {}).get("text_model")
    if text_model and isinstance(cfg.get("llm"), dict):
        cfg["llm"]["model"] = text_model
    return LLM(cfg)


def measure_router(split: str = "dev", llm=None) -> dict:
    """Yönlendiriciyi bir bölmenin sorularında ölç (yalnız soru metni + kategori etiketi; cevaplar kullanılmaz).
    -> {"n", "confusion": {gold: {pred: n}}, "rows": [(id, gold, pred, source)]}.  split yalnızca 'dev' olabilir."""
    if split != "dev":
        raise ValueError("yönlendirici yalnızca dev bölmesinde ölçülür (test bölmesine dokunulmaz)")
    from common.dataset import load_items
    from common.splits import load_split
    ids = set(load_split("dev"))
    conf = {g: {p: 0 for p in (*CATEGORIES, GENERAL)} for g in CATEGORIES}
    rows = []
    for it in load_items():
        if it.id not in ids:
            continue
        r = route_category(it.question, (it.meta or {}).get("options"), AUTO, llm)
        conf[it.category][r.category] += 1
        rows.append((it.id, it.category, r.category, r.source))
    return {"n": len(rows), "confusion": conf, "rows": rows}


# ====================================================================== girdi: şıklar, soru, görsel
_OPT_KEY = re.compile(r"(?:^|[,;\n])\s*[\(\[]?([A-Da-d])[\)\]]?\s*[=:.\)]\s*")


def parse_options(text: Optional[str]) -> dict:
    """'A=3,B=7' | 'A: 3; B: 7' | 'A) 3\\nB) 7' -> {'A': '3', 'B': '7'}. Harfsiz liste ('3,7,9') -> A,B,C.
    Boş -> {}. Hatalı (tek şık, 4'ten fazla, yinelenen harf, boş değer) -> InputError."""
    text = (text or "").strip()
    if not text:
        return {}
    ms = list(_OPT_KEY.finditer(text))
    opts: dict[str, str] = {}
    if ms and ms[0].start() == 0:
        for m, nxt in zip(ms, ms[1:] + [None]):
            k = m.group(1).upper()
            v = text[m.end():nxt.start() if nxt else len(text)].strip()
            if k in opts:
                raise InputError("bad_options", f"Şık harfi iki kez verilmiş: {k}")
            opts[k] = v
    else:
        parts = [p.strip() for p in re.split(r"[,;\n]", text) if p.strip()]
        if len(parts) > 4:
            raise InputError("bad_options", f"En fazla 4 şık desteklenir (A-D); {len(parts)} verildi.")
        opts = dict(zip("ABCD", parts))
    if any(not v for v in opts.values()):
        raise InputError("bad_options", "Boş şık var. Biçim: --options \"A=...,B=...\"")
    if len(opts) < 2:
        raise InputError("bad_options", "En az 2 şık gerekli. Biçim: --options \"A=...,B=...\" (harfler A-D)")
    return dict(sorted(opts.items()))


def clean_question(question: Optional[str]) -> str:
    q = " ".join((question or "").split())
    if not q:
        raise InputError("empty_question", "Soru boş. Görselle ilgili bir soru yazın.")
    return q


MAX_SIDE = 4096  # uzun kenar bundan büyükse küçültülür (araçlar tam çözünürlükte çalışır; LLM'e zaten küçülerek gider)
MIN_SIDE = 8
MAX_FILE_MB = 200
_FORMAT_HINTS = {
    ".pdf": "PDF bir görsel değil; sayfayı PNG/JPG olarak dışa aktarın.",
    ".heic": "HEIC/HEIF desteklenmiyor; JPG ya da PNG'ye çevirin.",
    ".heif": "HEIC/HEIF desteklenmiyor; JPG ya da PNG'ye çevirin.",
    ".svg": "SVG (vektör) desteklenmiyor; PNG'ye çevirin.",
    ".mp4": "Video desteklenmiyor; bir kareyi PNG/JPG olarak kaydedin.",
    ".mov": "Video desteklenmiyor; bir kareyi PNG/JPG olarak kaydedin.",
}
SUPPORTED = "PNG, JPG, BMP, WEBP, TIFF"


def _exif_orientation(path: Path) -> int:
    """EXIF yön etiketi (1-8); okunamazsa 1. Yalnızca bilgi notu için (çevirme işini cv2 yapar)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:  # noqa: BLE001 - PIL yok ya da EXIF yok
        return 1


def _header_size(path: Path) -> Optional[tuple[int, int]]:
    """(w, h) dosyayı çözmeden; PIL yoksa/okuyamazsa None."""
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None  # sınırı kendimiz uyguluyoruz
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


def normalize_image(img: np.ndarray, notes: Optional[list] = None, max_side: int = MAX_SIDE) -> np.ndarray:
    """Herhangi bir dizi -> boru hattı konvansiyonu: BGR uint8, 3 kanal. Girdi kanal sırası BGR(A) varsayılır.
    gri -> 3 kanal; alfa -> beyaz zemine bindirilir; 16-bit/float -> 8-bit; çok büyük -> max_side'a küçültülür."""
    notes = notes if notes is not None else []
    if not isinstance(img, np.ndarray) or img.ndim not in (2, 3) or img.size == 0:
        raise InputError("bad_image", "Görsel verisi geçersiz (boş ya da beklenmeyen boyut).")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise InputError("bad_image", f"Desteklenmeyen kanal sayısı: {img.shape[2]}")
    if img.dtype != np.uint8:
        if img.dtype == np.uint16:
            img = (img >> 8).astype(np.uint8)
            notes.append("16-bit -> 8-bit")
        elif img.dtype == bool:
            img = img.astype(np.uint8) * 255
        else:
            arr = np.nan_to_num(img.astype(np.float64))
            if arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = arr * 255.0
            img = np.clip(arr, 0, 255).astype(np.uint8)
            notes.append("float -> 8-bit")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        notes.append("gri -> 3 kanal")
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        if float(alpha.min()) < 1.0:
            notes.append("alfa kanalı beyaz zemine bindirildi")
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError("image_too_small", f"Görsel çok küçük ({w}x{h}); en az {MIN_SIDE}x{MIN_SIDE} px olmalı.")
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        notes.append(f"{w}x{h} -> {img.shape[1]}x{img.shape[0]} küçültüldü (uzun kenar sınırı {max_side})")
    return np.ascontiguousarray(img)


def load_user_image(path: Union[str, Path], max_side: int = MAX_SIDE) -> tuple[np.ndarray, dict]:
    """Kullanıcı görselini güvenle yükle -> (BGR uint8 görsel, bilgi). Hatalar InputError (açık mesaj).
    EXIF yönü uygulanır (telefon fotoğrafları), gri/alfa/16-bit normalize edilir, dev görseller küçültülür."""
    if not str(path).strip():
        raise InputError("no_image", "Görsel yolu boş.")
    p = Path(str(path)).expanduser().absolute()
    if not p.exists():
        raise InputError("file_not_found", f"Dosya bulunamadı: {p}")
    if p.is_dir():
        raise InputError("not_a_file", f"Bu bir klasör, görsel dosyası değil: {p}")
    try:
        size_b = p.stat().st_size
        if size_b == 0:
            raise InputError("empty_file", f"Dosya boş (0 bayt): {p}")
        if size_b > MAX_FILE_MB * 1024 * 1024:
            raise InputError("file_too_large", f"Dosya çok büyük ({size_b / 1e6:.0f} MB > {MAX_FILE_MB} MB): {p}")
        buf = np.fromfile(str(p), dtype=np.uint8)  # cv2.imread Windows'ta ASCII olmayan yolda çalışmıyor
    except OSError as e:
        raise InputError("unreadable", f"Dosya okunamadı: {p} ({e.strerror or e})") from e

    notes: list[str] = []
    hdr = _header_size(p)
    reduce = 1
    if hdr:  # çok büyük görseli tam çözmeden küçült (bellek): 1/2, 1/4, 1/8
        while reduce < 8 and max(hdr) / reduce > 2 * max_side:
            reduce *= 2
    is_jpeg = buf[:2].tobytes() == b"\xff\xd8"
    img = None
    if not is_jpeg and reduce == 1:
        raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)  # alfa/16-bit bilgisini korur (EXIF yönünü uygulamaz)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
            img = raw
        elif raw is not None and raw.dtype != np.uint8:
            notes.append(f"{raw.dtype} -> 8-bit")
    if img is None:
        flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
        img = cv2.imdecode(buf, flag)  # EXIF yönünü uygular, 8-bit BGR'ye çevirir
        if img is not None:
            o = _exif_orientation(p)
            if o not in (0, 1):
                notes.append(f"EXIF yönü uygulandı (orientation={o})")
    if img is None:
        img = _pil_fallback(p, notes)
    if img is None:
        ext = p.suffix.lower()
        hint = _FORMAT_HINTS.get(ext, f"Desteklenen biçimler: {SUPPORTED}.")
        raise InputError("unsupported_format",
                         f"Görsel çözülemedi (desteklenmeyen biçim ya da bozuk dosya): {p.name}. {hint}")
    orig = hdr or (img.shape[1] * reduce, img.shape[0] * reduce)
    img = normalize_image(img, notes, max_side)
    h, w = img.shape[:2]
    if reduce > 1 or any("küçültüldü" in n for n in notes):  # tek, gerçek özgün boyutlu not
        notes[:] = [n for n in notes if "küçültüldü" not in n]
        ow, oh = (orig[1], orig[0]) if (orig[0] > orig[1]) != (w > h) else orig  # EXIF 90° çevirdiyse
        notes.append(f"{ow}x{oh} -> {w}x{h} küçültüldü (uzun kenar sınırı {max_side})")
    if min(h, w) < 32:
        notes.append(f"uyarı: görsel çok küçük ({w}x{h}); sonuç güvenilmez olabilir")
    return img, {"path": str(p), "width": w, "height": h, "file_bytes": int(size_b), "notes": notes}


def _pil_fallback(p: Path, notes: list) -> Optional[np.ndarray]:
    """cv2'nin açamadığı biçimler (GIF, bazı TIFF'ler): PIL varsa ilk kareyi al."""
    try:
        from PIL import Image, ImageOps
        with Image.open(p) as im:
            n = getattr(im, "n_frames", 1)
            im = ImageOps.exif_transpose(im).convert("RGBA")
            arr = np.array(im)
        notes.append(f"PIL ile açıldı ({p.suffix.lower() or 'uzantısız'}" + (f", {n} kareden ilki)" if n > 1 else ")"))
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    except Exception:  # noqa: BLE001
        return None


# ====================================================================== çalıştırma
@dataclass
class AskResult:
    question: str
    options: dict
    route: Route
    result: Result
    image_info: dict
    trace_dir: Optional[str] = None
    warnings: list = field(default_factory=list)

    @property
    def answer(self) -> str:
        return self.result.final_answer

    @property
    def ok(self) -> bool:
        return bool(self.result.final_answer) and self.result.stopped_by != "error"

    @property
    def cost_usd(self) -> float:
        return self.result.cost_usd + self.route.cost_usd

    @property
    def n_calls(self) -> int:
        return self.result.n_calls + self.route.n_calls

    def to_dict(self) -> dict:
        r, m = self.result, self.result.meta or {}
        return {
            "ok": self.ok, "answer": r.final_answer, "answer_text": self.options.get(r.final_answer),
            "question": self.question, "options": self.options or None,
            "category": self.route.category,
            "route": {"category": self.route.category, "source": self.route.source, "reason": self.route.reason,
                      "scores": self.route.scores},
            "stopped_by": r.stopped_by, "verified": r.stopped_by == "verified",
            "final_from": m.get("final_from"), "draft": m.get("draft"), "verifier": m.get("verifier"),
            "steps": [step_dict(s) for s in r.steps],
            "n_steps": len(r.steps), "n_tool_calls": m.get("n_tool_calls"), "n_llm_calls": self.n_calls,
            "cost_usd": round(self.cost_usd, 6), "elapsed_s": m.get("elapsed_s"),
            "input_tokens": m.get("input_tokens"), "output_tokens": m.get("output_tokens"),
            "model": m.get("model"), "provider": m.get("provider"),
            "image": self.image_info, "trace_dir": self.trace_dir, "warnings": self.warnings,
        }


def _one_line(s: str, n: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def verdict(step: Step) -> Optional[dict]:
    v = step.verifier
    if v is None:
        return None
    if v.ok:
        kind = "accepted"
    elif (v.evidence or {}).get("unverifiable") or str(v.reason).startswith("VERIFIER HATASI"):
        kind = "unverifiable"
    else:
        kind = "rejected"
    return {"verdict": kind, "reason": v.reason, "suggested_answer": v.suggested_answer}


def step_dict(s: Step) -> dict:
    return {"idx": s.idx, "tool": s.tool, "params": s.params, "thought": s.thought,
            "observation": _one_line(s.observation_text, 300), "verifier": verdict(s),
            "error": s.error, "image_path": s.image_path}


def _trace_target(save_trace: Union[str, Path]) -> tuple[str, str]:
    """--save-trace DIR -> (runs_dir, run_id): TraceWriter DIR'in kendisine yazsın (DIR/<item>.json, DIR/images/)."""
    from agent.trace import safe_name
    d = Path(save_trace).expanduser().resolve()
    name = d.name or "ask"
    return str(d.parent), safe_name(name)


def ask(image: Union[str, Path, np.ndarray], question: str, options: Union[dict, str, None] = None,
        category: str = AUTO, config: Optional[dict] = None, max_steps: Optional[int] = None,
        use_verifier: bool = True, save_trace: Union[str, Path, None] = None, llm_router: bool = True,
        agent=None, llm=None, min_tool_calls: Optional[int] = None) -> AskResult:
    """Herhangi bir görsel + soru -> AskResult. Girdi hataları InputError.

    image: dosya yolu (EXIF yönü uygulanır) ya da BGR/gri np.ndarray. options: {'A': ..} ya da 'A=..,B=..'.
    category: auto | ocr | counting | chart | general. agent: hazır Agent (demo/testler); yoksa config'ten kurulur.
    llm: yönlendirme çağrısının LLM'i (yoksa config'ten; llm_router=False ise hiç çağrılmaz)."""
    from agent.loop import Agent
    from common.config import deep_merge, load_config

    q = clean_question(question)
    opts = parse_options(options) if isinstance(options, str) else dict(options or {})
    if isinstance(image, np.ndarray):
        notes: list[str] = []
        img = normalize_image(image, notes)
        info = {"path": None, "width": img.shape[1], "height": img.shape[0], "file_bytes": None, "notes": notes}
        key = hashlib.sha1(img.tobytes()[:1 << 20] + q.encode("utf-8")).hexdigest()[:10]
    else:
        img, info = load_user_image(image)
        key = hashlib.sha1((str(info["path"]) + f":{info['file_bytes']}:" + q).encode("utf-8")).hexdigest()[:10]

    cfg = config if config is not None else load_config()
    trace_dir = None
    if agent is None:
        if save_trace:
            runs_dir, run_id = _trace_target(save_trace)
            cfg = deep_merge(cfg, {"agent": {"runs_dir": runs_dir}})
            agent = Agent(config=cfg, run_id=run_id, save_trace=True)
        else:
            agent = Agent(config=cfg, save_trace=False)
    if agent.writer is not None:
        trace_dir = str(agent.writer.dir)

    category = (category or AUTO).strip().lower()
    r_llm = None
    if category == AUTO and llm_router and route_by_rules(q) is None:
        r_llm = llm if llm is not None else router_llm(agent.config)
    route = route_category(q, opts, category, r_llm)

    item = Item(id=f"ask_{key}", image_path=info["path"] or "", question=q, answer="", category=route.category,
                meta={"options": opts} if opts else {})
    # general: verifier yok. use_verifier=False vermek loop'un "verifier yok" uyarısını da susturur; araç seti
    # agent.tools_by_category'de 'general' anahtarı olmadığı için "tüm araçlar"dır (Agent.allowed_tools -> None).
    verif = bool(use_verifier and route.category != GENERAL)
    result = agent.run(item, max_steps=max_steps, use_verifier=verif, image=img, min_tool_calls=min_tool_calls)

    warnings = [n for n in info["notes"] if n.startswith("uyarı")]
    if result.stopped_by == "error":
        errs = [s.observation_text for s in result.steps if s.error == "llm_error"]
        warnings.append("LLM çağrısı başarısız oldu" + (f": {_one_line(errs[-1], 200)}" if errs else "")
                        + ("; cevap araçsız taslaktan" if result.final_answer else ""))
    elif result.stopped_by == "max_steps":
        warnings.append("adım sınırı doldu; son aday cevap döndürüldü (--max-steps ile artırılabilir)")
    if trace_dir:
        from common.images import save_image
        save_image(Path(trace_dir) / "input.png", img)  # yüklenmiş (yönü düzeltilmiş) girdi: trace kendi kendine yeter
    return AskResult(q, opts, route, result, info, trace_dir, warnings)


# ====================================================================== CLI çıktısı
_STOP_TR = {
    "verified": "verifier onayladı",
    "unverifiable": "verifier bu soruyu kontrol edemedi (cevap kabul edildi)",
    "planner_stop": "verifier yok/kapalı; planner'ın cevabı",
    "max_steps": "adım sınırı doldu; son aday cevap",
    "kept_draft": "değişiklik kapısı araçsız taslağı korudu",
    "error": "LLM hatası",
}
_VERDICT_TR = {"accepted": "ONAY", "rejected": "RED", "unverifiable": "DOĞRULANAMADI"}


def _params_brief(s: Step) -> str:
    if s.tool in ("answer", "draft"):
        return f"cevap={s.params.get('answer')!r}"
    if s.tool in ("invalid", "error"):
        return ""
    return _one_line(", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (s.params or {}).items()), 70)


def format_steps(steps: list) -> list[str]:
    out = []
    for n, s in enumerate(steps):
        name = {"draft": "taslak", "answer": "cevap"}.get(s.tool, s.tool)
        line = f"  {n:>2}. {name:<16} {_params_brief(s)}"
        obs = _one_line(s.observation_text, 110)
        if s.tool == "draft":
            obs = "araçsız ilk bakış"
        if obs:
            line += f"\n      -> {obs}"
        v = verdict(s)
        if v:
            line += f"\n      verifier: {_VERDICT_TR[v['verdict']]} - {_one_line(v['reason'], 110)}"
            if v["suggested_answer"] and v["verdict"] == "rejected":
                line += f" (öneri: {v['suggested_answer']!r})"
        if s.error:
            line += f"   [{s.error}]"
        out.append(line)
    return out


def format_text(a: AskResult) -> str:
    r, m = a.result, a.result.meta or {}
    ans = r.final_answer or "(cevap üretilemedi)"
    if a.options.get(r.final_answer):
        ans += f"  ({a.options[r.final_answer]})"
    lines = [f"Cevap: {ans}",
             f"Kategori: {a.route.label()}",
             f"Durum: {r.stopped_by} - {_STOP_TR.get(r.stopped_by, '')}"
             + (f" | kaynak: {m.get('final_from')}" if m.get("final_from") else ""),
             f"Görsel: {a.image_info['width']}x{a.image_info['height']}"
             + ("".join(f" | {n}" for n in a.image_info["notes"]) if a.image_info["notes"] else ""),
             "Adımlar:"]
    lines += format_steps(r.steps) or ["  (adım yok)"]
    lines.append(f"Maliyet: ${a.cost_usd:.4f} | LLM çağrısı: {a.n_calls} | araç çağrısı: {m.get('n_tool_calls')} | "
                 f"süre: {m.get('elapsed_s')} sn | model: {m.get('provider')}/{m.get('model')}")
    for w in a.warnings:
        lines.append(f"UYARI: {w}")
    if a.trace_dir:
        lines.append(f"Trace: {Path(a.trace_dir) / (a.result.item_id + '.json')}  (ara görseller: images/, girdi: input.png)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m agent.ask", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help=f"görsel dosyası ({SUPPORTED})")
    ap.add_argument("question", help="görselle ilgili soru (İngilizce önerilir)")
    ap.add_argument("--options", default=None, help='çoktan seçmeli şıklar: "A=..,B=..,C=.." (en fazla 4, A-D)')
    ap.add_argument("--category", default=AUTO, choices=CATEGORY_CHOICES,
                    help="auto (varsayılan): sorudan yönlendir; general: verifier yok, tüm araçlar")
    ap.add_argument("--config", default=None, help="config dosyası (ör. configs/claude_small.yaml)")
    ap.add_argument("--max-steps", type=int, default=None, help="planner adım sınırı (config: agent.max_steps)")
    ap.add_argument("--json", action="store_true", help="makine-okur JSON çıktı (stdout); günlükler stderr'e")
    ap.add_argument("--save-trace", default=None, metavar="DIR",
                    help="trace JSON'u, ara görseller ve girdi görseli bu klasöre yazılır")
    ap.add_argument("--no-verifier", action="store_true", help="verifier'ı kapat")
    ap.add_argument("--min-tool-calls", type=int, default=None,
                    help="cevaptan önce en az k araç çağrısı (config: agent.min_tool_calls; 0 = araçsız cevap serbest)")
    ap.add_argument("--no-llm-router", action="store_true",
                    help="auto yönlendirmede LLM çağrısı yapma (kurallar belirsizse general)")
    ap.add_argument("--provider", default=None, help="config'teki llm.provider'ı ez (ör. mock)")
    ap.add_argument("--model", default=None, help="config'teki llm.model'i ez")
    ap.add_argument("-v", "--verbose", action="store_true", help="ayrıntılı günlük (stderr)")
    return ap




def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")

    def fail(code: str, message: str, exit_code: int) -> int:
        if args.json:
            print(json.dumps({"ok": False, "error": {"code": code, "message": message}}, ensure_ascii=False))
        else:
            print(f"HATA: {message}", file=sys.stderr)
        return exit_code

    try:  # ucuz kontroller config yüklenmeden önce; görsel ask() içinde, Agent kurulmadan önce yüklenir
        clean_question(args.question)
        parse_options(args.options)
        if args.max_steps is not None and args.max_steps < 1:
            raise InputError("bad_max_steps", "--max-steps en az 1 olmalı.")
        if args.config and not Path(args.config).exists():
            from common.config import resolve_path
            if not resolve_path(args.config).exists():
                raise InputError("config_not_found", f"Config dosyası bulunamadı: {args.config}")
    except InputError as e:
        return fail(e.code, str(e), EXIT_INPUT)

    from common.config import load_config, resolve_path, runtime_overrides
    if args.provider == "mock" and not args.model:
        args.model = "mock"  # gerçek modelin fiyatı mock'a yazılmasın
    llm_over = {k: v for k, v in {"provider": args.provider, "model": args.model}.items() if v}
    cfg_path = args.config
    if cfg_path and not Path(cfg_path).exists():
        cfg_path = str(resolve_path(cfg_path))
    try:
        # verifier'lar config'i kendileri okur (load_config()): aynı sağlayıcı/modeli görsünler
        with runtime_overrides({"llm": llm_over} if llm_over else None, cfg_path):
            res = ask(args.image, args.question, options=args.options, category=args.category,
                      config=load_config(), max_steps=args.max_steps, use_verifier=not args.no_verifier,
                      save_trace=args.save_trace, llm_router=not args.no_llm_router,
                      min_tool_calls=args.min_tool_calls)
    except InputError as e:
        return fail(e.code, str(e), EXIT_INPUT)
    except KeyboardInterrupt:
        return fail("interrupted", "kullanıcı durdurdu", 130)
    except Exception as e:  # noqa: BLE001 - kimlik/ağ/kurulum hataları: iz yerine açık mesaj
        log.debug("ask başarısız", exc_info=True)
        return fail("runtime_error", f"{type(e).__name__}: {e}", EXIT_RUNTIME)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        print(format_text(res))
    return EXIT_OK if res.ok else EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
