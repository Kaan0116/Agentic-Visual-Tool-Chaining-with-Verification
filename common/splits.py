"""Sabit tohumlu dev/test bölmesi.

Kategori içinde ayrı ayrı böler. TSV değişmez; çıktı data/splits/*.json kimlik listesidir.
Aynı tohum her çalıştırmada aynı kümeleri üretir.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Optional

from common.config import resolve_path
from common.dataset import PROJECT_CATEGORIES, load_items

DEFAULT_SEED = 42
DEFAULT_DEV_RATIO = 0.3
SPLITS_DIR = "data/splits"
SPLIT_NAMES = ("dev", "test")


def assign_splits(items: Iterable, dev_ratio: float = DEFAULT_DEV_RATIO,
                  seed: int = DEFAULT_SEED) -> dict[str, dict]:
    """Her kategoriyi kendi içinde böler.

    Döner: {"dev": {"ids", "by_category"}, "test": {...}}.
    Kimlikler dosyada sıralı durur. Kümenin kendisi `seed` ile belirlenir.
    """
    groups: dict[str, list[str]] = {}
    for it in items:
        groups.setdefault(it.category, []).append(it.id)

    order = [c for c in PROJECT_CATEGORIES if c in groups]
    order += sorted(c for c in groups if c not in order)

    rng = random.Random(seed)
    dev_by: dict[str, list[str]] = {}
    test_by: dict[str, list[str]] = {}
    for cat in order:
        ids = list(groups[cat])
        rng.shuffle(ids)
        n_dev = round(len(ids) * dev_ratio)
        dev_by[cat] = sorted(ids[:n_dev])
        test_by[cat] = sorted(ids[n_dev:])

    def _pack(by_category: dict[str, list[str]]) -> dict:
        flat = sorted(i for ids in by_category.values() for i in ids)
        return {"ids": flat, "by_category": by_category}

    return {"dev": _pack(dev_by), "test": _pack(test_by)}


def _payload(name: str, packed: dict, dev_ratio: float, seed: int) -> dict:
    return {
        "split": name,
        "seed": seed,
        "dev_ratio": dev_ratio,
        "ids": packed["ids"],
        "by_category": packed["by_category"],
    }


def _counts(packed: dict) -> dict[str, int]:
    return {cat: len(ids) for cat, ids in packed["by_category"].items()}


def write_splits(items: Iterable, dest: str | Path = SPLITS_DIR,
                 dev_ratio: float = DEFAULT_DEV_RATIO, seed: int = DEFAULT_SEED) -> dict:
    """dev.json, test.json ve manifest.json yazar. İkinci çağrı aynı baytları üretir."""
    assigned = assign_splits(items, dev_ratio=dev_ratio, seed=seed)
    dest = resolve_path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for name in SPLIT_NAMES:
        _dump(dest / f"{name}.json", _payload(name, assigned[name], dev_ratio, seed))

    manifest = {
        "seed": seed,
        "dev_ratio": dev_ratio,
        "counts": {name: _counts(assigned[name]) for name in SPLIT_NAMES},
    }
    _dump(dest / "manifest.json", manifest)
    return {"dev": assigned["dev"], "test": assigned["test"], "manifest": manifest}


def load_split(name: str, splits_dir: str | Path = SPLITS_DIR) -> list[str]:
    """'dev' veya 'test' kimlik listesi. load_items(ids=...) ile kullanılır."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"Bölme 'dev' veya 'test' olmalı, gelen: {name}")
    path = resolve_path(splits_dir) / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["ids"])


def select_items(split: Optional[str] = None, categories: Optional[Iterable[str]] = None,
                 ids: Optional[Iterable[str]] = None, limit: Optional[int] = None,
                 tsv: str | Path = "data/VTC-Bench.tsv") -> list:
    """Koşu betiklerinin (ajan, baseline) ortak item seçimi: bölme ∩ kategoriler ∩ kimlikler, sonra
    kategori başına en fazla `limit` item (dosya sırasıyla). Ajan ve baseline aynı argümanlarla aynı
    soruları görür."""
    from common.dataset import PROJECT_CATEGORIES

    wanted = set(ids) if ids else None
    if split and split != "all":
        sp = set(load_split(split))
        wanted = sp if wanted is None else wanted & sp
    if wanted is not None and not wanted:
        return []
    items = load_items(tsv, list(categories or PROJECT_CATEGORIES), ids=wanted)
    if limit:
        per: dict[str, int] = {}
        kept = []
        for it in items:
            if per.get(it.category, 0) < limit:
                per[it.category] = per.get(it.category, 0) + 1
                kept.append(it)
        items = kept
    return items


def _dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(splits_dir: Optional[str] = None) -> None:
    written = write_splits(load_items(), dest=splits_dir or SPLITS_DIR)
    counts = written["manifest"]["counts"]
    print(f"dev  {counts['dev']}  toplam {len(written['dev']['ids'])}")
    print(f"test {counts['test']}  toplam {len(written['test']['ids'])}")


if __name__ == "__main__":
    main()
