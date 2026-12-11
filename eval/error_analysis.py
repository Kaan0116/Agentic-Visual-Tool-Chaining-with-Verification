"""Hata analizi: ajanın yanlış yaptığı örnekleri elle etiketleme için CSV'ye yazar, etiketlenmiş CSV'yi özetler.

  python -m eval.error_analysis runs/agent_dev --baseline runs/baseline_dev
      -> runs/agent_dev/error_analysis.csv   (Excel'de açılır: UTF-8 BOM)
  python -m eval.error_analysis runs/agent_dev --summarize
      -> etiketlenmiş CSV'den kategori x hata_tipi tablosu

Elle doldurulacak sütunlar: hata_tipi, not. Dosya zaten varsa doldurulmuş etiketler KORUNUR (yalnızca yeni
yanlışlar eklenir). "otomatik_ipucu" trace'ten çıkarılan bir öneridir, etiket değildir.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common.types import Item
from eval.judge import add_judge_args, is_correct, judge_from_args
from eval.metrics import CATEGORY_ORDER
from eval.runs import load_run, run_dir

ERROR_TYPES = ("yanlış_araç", "araç_çıktısı_bozuk", "planner_mantık_hatası", "verifier_yanlış_onay",
               "verifier_yanlış_ret", "veri_etiketi_şüpheli")
COLUMNS = ["item_id", "kategori", "soru", "ajan_cevabı", "gold", "baseline_cevabı", "baseline_doğru",
           "stopped_by", "adım", "araçlar", "verifier_kararları", "otomatik_ipucu", "hata_tipi", "not", "trace"]
CSV_NAME = "error_analysis.csv"


def _with_option(item: Item, ans: str) -> str:
    opts = item.meta.get("options") or {}
    a = (ans or "").strip()
    return f"{a} ({opts[a]})" if a in opts else a


def verifier_decisions(steps: list) -> list[tuple[str, str]]:
    out = []
    for s in steps:
        v = s.get("verifier")
        if s.get("tool") != "answer" or not v:
            continue
        if v.get("ok"):
            d = "onay"
        elif (v.get("evidence") or {}).get("unverifiable"):
            d = "doğrulanamadı"
        elif str(v.get("reason", "")).startswith("VERIFIER HATASI"):
            d = "hata"
        else:
            d = "ret"
        out.append((str((s.get("params") or {}).get("answer", "")), d))
    return out


def auto_hint(rec: dict, judge=None) -> str:
    item, steps = rec["item"], rec["steps"]
    hints = []
    decs = verifier_decisions(steps)
    if rec["stopped_by"] == "verified":
        hints.append("verifier_yanlış_onay?")
    store = judge.store_path(Path(rec["trace_path"]).parent) if judge is not None and rec.get("trace_path") else None
    if any(d == "ret" and is_correct(item, a, judge, store) for a, d in decs):
        hints.append("verifier_yanlış_ret? (gold reddedildi)")
    if any(s.get("error") == "tool_error" for s in steps):
        hints.append("araç hatası var")
    if any(s.get("tool") == "invalid" for s in steps):
        hints.append("geçersiz planner çıktısı")
    if rec["n_tool_calls"] == 0:
        hints.append("hiç araç kullanılmadı")
    if rec["stopped_by"] == "max_steps":
        hints.append("adım limiti doldu")
    if rec["stopped_by"] == "error":
        hints.append("LLM hatası")
    return "; ".join(hints)


def build_rows(recs: list[dict], baseline: dict, judge=None) -> list[dict]:
    rows = []
    for r in recs:
        if r["correct"]:
            continue
        item = r["item"]
        b = baseline.get(r["item_id"])
        tools = [s.get("tool") for s in r["steps"] if s.get("tool") not in ("answer",)]
        rows.append({
            "item_id": r["item_id"], "kategori": r["category"], "soru": item.question[:200].replace("\n", " "),
            "ajan_cevabı": _with_option(item, r["final_answer"]), "gold": _with_option(item, item.answer),
            "baseline_cevabı": _with_option(item, b["final_answer"]) if b else "",
            "baseline_doğru": ("evet" if b["correct"] else "hayır") if b else "",
            "stopped_by": r["stopped_by"], "adım": r["n_steps"], "araçlar": " > ".join(tools),
            "verifier_kararları": " | ".join(f"{a}:{d}" for a, d in verifier_decisions(r["steps"])),
            "otomatik_ipucu": auto_hint(r, judge), "hata_tipi": "", "not": "", "trace": r.get("trace_path", ""),
        })
    return rows


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def merge_labels(new_rows: list[dict], old_rows: list[dict]) -> list[dict]:
    old = {r["item_id"]: r for r in old_rows}
    for r in new_rows:
        o = old.get(r["item_id"])
        if o:
            r["hata_tipi"], r["not"] = o.get("hata_tipi", ""), o.get("not", "")
    return new_rows


def summarize_labels(rows: list[dict]) -> str:
    counts: dict = defaultdict(Counter)
    bad = []
    for r in rows:
        lab = (r.get("hata_tipi") or "").strip()
        if lab and lab not in ERROR_TYPES:
            bad.append((r["item_id"], lab))
        counts[r["kategori"]][lab or "(etiketsiz)"] += 1
    cats = [c for c in CATEGORY_ORDER if c in counts] + sorted(set(counts) - set(CATEGORY_ORDER))
    labels = list(ERROR_TYPES) + sorted({l for c in counts.values() for l in c} - set(ERROR_TYPES))
    lines = ["| hata_tipi | " + " | ".join(cats) + " | toplam |", "|---|" + "---:|" * (len(cats) + 1)]
    for lab in labels:
        vals = [counts[c][lab] for c in cats]
        if sum(vals):
            lines.append(f"| {lab} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
    if bad:
        lines.append("\nUYARI: tanımsız etiketler: " + ", ".join(f"{i}={l}" for i, l in bad)
                     + f". Geçerli: {', '.join(ERROR_TYPES)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--baseline", default=None, help="baseline koşusu (cevabı yan yana göstermek için)")
    ap.add_argument("--summarize", action="store_true", help="etiketlenmiş CSV'yi özetle")
    ap.add_argument("--out", default=None, help=f"varsayılan: <koşu>/{CSV_NAME}")
    add_judge_args(ap)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    d = run_dir(args.run)
    out = Path(args.out) if args.out else d / CSV_NAME

    if args.summarize:
        if not out.exists():
            print(f"{out} yok; önce etiketleme CSV'sini üretin.")
            return 1
        rows = read_csv(out)
        print(f"## Hata tipleri ({len(rows)} yanlış, {out})\n")
        print(summarize_labels(rows))
        return 0

    judge = judge_from_args(args)
    recs = load_run(d, judge=judge)
    baseline = {r["item_id"]: r for r in load_run(args.baseline, judge=judge)} if args.baseline else {}
    rows = build_rows(recs, baseline, judge)
    if out.exists():
        rows = merge_labels(rows, read_csv(out))
    write_csv(out, rows)
    hints = Counter(h.strip() for r in rows for h in r["otomatik_ipucu"].split(";") if h.strip())
    print(f"{len(recs)} item, {len(rows)} yanlış -> {out}")
    print("Kategori: " + ", ".join(f"{c}={n}" for c, n in Counter(r['kategori'] for r in rows).items()))
    if hints:
        print("Otomatik ipuçları: " + ", ".join(f"{h}={n}" for h, n in hints.most_common()))
    print(f"hata_tipi seçenekleri: {', '.join(ERROR_TYPES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
