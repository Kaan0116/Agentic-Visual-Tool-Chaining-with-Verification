import json

import pytest

from common.config import REPO_ROOT
from common.dataset import load_items
from common.splits import assign_splits, load_split, write_splits
from common.types import Item


def _items():
    items = [Item(f"ocr_{i}", "", "q", "a", "ocr") for i in range(10)]
    items += [Item(f"counting_{i}", "", "q", "a", "counting") for i in range(7)]
    return items


def test_assign_splits_is_deterministic_and_disjoint():
    items = _items()
    first = assign_splits(items, dev_ratio=0.3, seed=42)
    second = assign_splits(items, dev_ratio=0.3, seed=42)
    assert first == second

    dev, test = set(first["dev"]["ids"]), set(first["test"]["ids"])
    assert not (dev & test)
    assert dev | test == {it.id for it in items}
    assert first["dev"]["ids"] == sorted(first["dev"]["ids"])
    assert len(first["dev"]["by_category"]["ocr"]) == round(10 * 0.3)
    assert len(first["dev"]["by_category"]["counting"]) == round(7 * 0.3)
    assert assign_splits(items, seed=1)["dev"]["ids"] != assign_splits(items, seed=2)["dev"]["ids"]


def test_write_splits_is_stable(tmp_path):
    items = _items()
    write_splits(items, dest=tmp_path, dev_ratio=0.3, seed=42)
    first = (tmp_path / "dev.json").read_bytes()
    write_splits(items, dest=tmp_path, dev_ratio=0.3, seed=42)
    assert (tmp_path / "dev.json").read_bytes() == first
    assert load_split("dev", tmp_path) == json.loads(first)["ids"]


@pytest.mark.skipif(not (REPO_ROOT / "data" / "VTC-Bench.tsv").exists(), reason="veri yok")
def test_real_split_counts_match_files():
    items = load_items()
    got = assign_splits(items)
    assert {cat: len(ids) for cat, ids in got["dev"]["by_category"].items()} == {
        "ocr": 15, "counting": 26, "chart": 30}
    assert {cat: len(ids) for cat, ids in got["test"]["by_category"].items()} == {
        "ocr": 35, "counting": 59, "chart": 70}
    dev_ids, test_ids = set(got["dev"]["ids"]), set(got["test"]["ids"])
    assert not (dev_ids & test_ids)
    assert dev_ids | test_ids == {it.id for it in items}

    splits = REPO_ROOT / "data" / "splits"
    for name in ("dev", "test"):
        on_disk = json.loads((splits / f"{name}.json").read_text(encoding="utf-8"))
        assert on_disk["seed"] == 42 and on_disk["dev_ratio"] == 0.3
        assert on_disk["ids"] == got[name]["ids"]
        assert on_disk["by_category"] == got[name]["by_category"]
        assert load_split(name) == got[name]["ids"]

    manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["dev"] == {"ocr": 15, "counting": 26, "chart": 30}
    assert manifest["counts"]["test"] == {"ocr": 35, "counting": 59, "chart": 70}
