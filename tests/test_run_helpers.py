"""Koşu yardımcıları: ortak item seçimi ve CLI config geçersiz kılma."""
from common.config import load_config, runtime_overrides
from common.splits import load_split, select_items


def test_select_items_split_category_limit():
    dev = set(load_split("dev"))
    items = select_items("dev", ["ocr", "chart"], limit=3)
    assert len(items) == 6 and all(it.id in dev for it in items)
    assert {it.category for it in items} == {"ocr", "chart"}
    assert len(select_items("all", ["counting"])) == 85
    test_id = load_split("test")[0]
    assert select_items("dev", ids=[test_id]) == []  # bölme dışı kimlik seçilmez


def test_runtime_overrides_reach_argless_load_config():
    base = load_config()["llm"]["provider"]
    with runtime_overrides({"llm": {"provider": "mock", "model": "mock"}}):
        cfg = load_config()  # verifier_llm gibi argümansız okuyanlar da görür
        assert cfg["llm"]["provider"] == "mock" and cfg["llm"]["model"] == "mock"
        assert load_config(overrides={"llm": {"model": "x"}})["llm"]["model"] == "x"
    assert load_config()["llm"]["provider"] == base  # çıkışta geri alınır
