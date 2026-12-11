"""Koşu klasörü (runs/<run_id>/) okuyucu: ajan ve baseline aynı biçimi yazar.

Kaynak item başına JSON dosyalarıdır (summary.jsonl değil): aynı run_id ile tekrar başlatılan koşular
summary.jsonl'a satır ekler, JSON dosyası ise item başına tektir.
Doğruluk her okumada eval.normalize.answers_match ile yeniden hesaplanır ("correct_strict"). load_run(...,
judge=Judge()) verilirse kuralın yanlış dediği cevaplar LLM judge'a da sorulur ve "correct" judge'lı karar olur.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from common.config import resolve_path
import re

from common.types import Item
from eval.normalize import answers_match

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def chance_prob(item: Item) -> float:
    """Rastgele tahminin doğru olma olasılığı: çoktan seçmelide 1/şık sayısı, serbest metinde 0."""
    opts = item.meta.get("options") or {}
    return 1.0 / len(opts) if opts else 0.0


def subgroup(item: Item) -> str:
    """Hata analizi alt grubu. OCR: gold/soru CJK (Çince/Japonca/Korece) karakter içeriyor mu."""
    if item.category == "ocr":
        text = item.question + " " + item.answer + " " + " ".join((item.meta.get("options") or {}).values())
        return "ocr_cjk" if _CJK.search(text) else "ocr_latin"
    return item.category

NON_TOOL = {"answer", "invalid", "error", "draft"}
SKIP_FILES = {"config.json"}


def run_dir(path: str | Path) -> Path:
    """'runs/x', 'x' (runs/ altında) ya da mutlak yol."""
    p = Path(path)
    if p.exists():
        return p
    q = resolve_path(p)
    if q.exists():
        return q
    q = resolve_path("runs") / p
    if q.exists():
        return q
    raise FileNotFoundError(f"koşu klasörü bulunamadı: {path}")


def record_from_json(rec: dict, judge=None, store: Optional[Path] = None) -> dict:
    """judge verilirse (eval.judge.Judge) "correct" judge'lı karar olur; "correct_strict" her zaman kurallıdır."""
    item_d, res = rec["item"], rec["result"]
    item = Item(**item_d)
    steps = res.get("steps") or []
    final = res.get("final_answer", "")
    verifier_calls = [s for s in steps if s.get("tool") == "answer" and s.get("verifier")]
    strict = bool(answers_match(item, final))
    out = {
        "item_id": item.id, "category": item.category, "final_answer": final, "gold": item.answer,
        "correct": strict,
        "correct_strict": strict,
        "judged": judge is not None,
        "stopped_by": res.get("stopped_by", ""),
        "n_steps": len(steps),
        "n_tool_calls": sum(1 for s in steps if s.get("tool") not in NON_TOOL),
        # hatasız (tekrar/araç hatası olmayan) araç çağrıları: "araçsız cevap" oranı bundan hesaplanır
        "n_tool_ok": sum(1 for s in steps if s.get("tool") not in NON_TOOL and not s.get("error")),
        "chance": chance_prob(item),
        "subgroup": subgroup(item),
        "n_answers": sum(1 for s in steps if s.get("tool") == "answer"),
        "n_verifier_calls": len(verifier_calls),
        "n_calls": int(res.get("n_calls", 0)),
        "cost_usd": float(res.get("cost_usd", 0.0)),
        "meta": res.get("meta") or {},
        "item": item, "steps": steps,
    }
    if judge is not None:
        j = judge.judge(item, final, store)
        out["correct"] = bool(j["correct"])
        out["judge"] = j
    return out


def load_run(path: str | Path, ids: Optional[Iterable[str]] = None, judge=None) -> list[dict]:
    """judge: eval.judge.Judge; kararlar <koşu>/judge_<model>.jsonl dosyasında saklanır ve tekrar kullanılır."""
    d = run_dir(path)
    store = judge.store_path(d) if judge is not None else None
    wanted = set(ids) if ids is not None else None
    out = []
    for f in sorted(d.glob("*.json")):
        if f.name in SKIP_FILES:
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(rec, dict) or "item" not in rec or "result" not in rec:
            continue
        if wanted is not None and rec["item"].get("id") not in wanted:
            continue
        r = record_from_json(rec, judge, store)
        r["trace_path"] = str(f)
        out.append(r)
    return out


def run_config(path: str | Path) -> dict:
    f = run_dir(path) / "config.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
