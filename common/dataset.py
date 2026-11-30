"""VTC-Bench TSV -> Item dönüştürücü.

data/VTC-Bench.tsv sütunları: index, id, category, image, question, answer, A, B, C, D
data/VTC-Bench_GTToolChain.tsv ayrıca: model_tools_gt (referans araç zinciri, sadece analiz için)

Item.category, id önekinden alınır ("ocr_12" -> "ocr"). Çoktan seçmeli sorularda
şıklar meta["options"] = {"A": "...", ...} olarak saklanır, gold cevap harftir.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable, Optional

from common.config import resolve_path
from common.types import Item

DEFAULT_TSV = "data/VTC-Bench.tsv"
DEFAULT_GT_TSV = "data/VTC-Bench_GTToolChain.tsv"
PROJECT_CATEGORIES = ("ocr", "counting", "chart")
_QUOTED = re.compile(r"[\"“”]+\s*([^\"“”,\[\]]+?)\s*[\"“”]+")


def _category_from_id(item_id: str) -> str:
    return item_id.rsplit("_", 1)[0]


def parse_toolchain(s: str) -> list[str]:
    # TSV'de akıllı tırnaklar karışık; JSON yerine esnek regex
    return [m.group(1).strip() for m in _QUOTED.finditer(s or "")]


def load_items(tsv_path: str | Path = DEFAULT_TSV,
               categories: Optional[Iterable[str]] = PROJECT_CATEGORIES,
               gt_toolchain_path: Optional[str | Path] = DEFAULT_GT_TSV,
               ids: Optional[Iterable[str]] = None) -> list[Item]:
    tsv_path = resolve_path(tsv_path)
    data_root = tsv_path.parent
    cats = set(categories) if categories else None
    wanted = set(ids) if ids else None

    gt = {}
    if gt_toolchain_path and resolve_path(gt_toolchain_path).exists():
        with open(resolve_path(gt_toolchain_path), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                gt[row["id"]] = parse_toolchain(row.get("model_tools_gt", ""))

    items = []
    with open(tsv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cat = _category_from_id(row["id"])
            if cats and cat not in cats:
                continue
            if wanted and row["id"] not in wanted:
                continue
            options = {k: row[k].strip() for k in "ABCD" if (row.get(k) or "").strip()}
            meta = {"index": int(row["index"]), "source_category": row["category"]}
            if options:
                meta["options"] = options
            if row["id"] in gt:
                meta["gt_toolchain"] = gt[row["id"]]
            items.append(Item(id=row["id"], image_path=str(data_root / row["image"]),
                              question=row["question"].strip(), answer=row["answer"].strip(),
                              category=cat, meta=meta))
    return items


def format_question(item: Item) -> str:
    """Soru + (varsa) şıklar; planner ve baseline aynı metni görmeli."""
    q = item.question
    opts = item.meta.get("options")
    if opts:
        q += "\n\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in opts.items())
        q += "\nAnswer with the option letter only (A, B, C or D)."
    return q
