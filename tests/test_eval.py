"""eval/ testleri: metrikler, koşu okuyucu, ablation tablosu, hata analizi, verifier ölçümü, maliyet raporu."""
import json
from dataclasses import asdict

import pytest

from agent.trace import TraceWriter
from common.types import Item, Result, Step, VerifyResult
from eval import ablation, cost_report, error_analysis, verifier_stats
from eval.metrics import bootstrap_ci, compare, mcnemar, summarize
from eval.runs import load_run


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 6 + [False] * 4
    m = mcnemar(a, b)
    assert (m["b01"], m["b10"]) == (6, 0)
    assert m["p_value"] == pytest.approx(2 / 2 ** 6)  # 2 * C(6,0) / 2^6
    assert mcnemar([True, False], [True, False])["p_value"] == 1.0
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_bootstrap_ci_bounds_and_determinism():
    vals = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(vals)
    assert 0.18 < lo < 0.3 < hi < 0.42
    assert bootstrap_ci(vals) == (lo, hi)
    assert bootstrap_ci([1.0] * 5) == (1.0, 1.0)


def _item(i, cat, gold, options=None):
    return Item(f"{cat}_{i}", "", "q?", gold, cat, {"options": options} if options else {})


def _write(writer, item, final, steps=None, stopped="planner_stop", cost=0.01, calls=1):
    writer.write(item, Result(item.id, final, steps or [Step(0, "", "answer", {"answer": final}, "")],
                              calls, cost, stopped))


@pytest.fixture
def runs(tmp_path):
    opts = {"A": "1", "B": "2"}
    items = [_item(1, "counting", "A", opts), _item(2, "counting", "B", opts), _item(3, "ocr", "HELLO"),
             _item(4, "chart", "A", opts)]
    base = TraceWriter("base", tmp_path)
    agent = TraceWriter("full", tmp_path)
    nv = TraceWriter("nv", tmp_path)
    for it, b, a, n in zip(items, ["A", "A", "hello", "B"], ["A", "B", "HELLO.", "A"], ["A", "A", "HELLO", "A"]):
        _write(base, it, b, stopped="single_shot")
        rej = VerifyResult(False, "count mismatch", suggested_answer=it.answer)
        acc = VerifyResult(True, "ok")
        steps = [Step(0, "", "count_components", {}, "obs"),
                 Step(1, "", "answer", {"answer": n}, "", verifier=rej if n != a else acc),
                 Step(2, "", "answer", {"answer": a}, "", verifier=acc)]
        _write(agent, it, a, steps, stopped="verified", cost=0.05, calls=3)
        _write(nv, it, n, cost=0.03, calls=2)
    # tekrar başlatılan koşu summary.jsonl'a satır ekler; okuyucu JSON dosyalarını sayar
    _write(agent, items[0], "A", stopped="verified")
    return tmp_path, items


def test_load_run_and_summarize(runs):
    root, _ = runs
    recs = load_run(root / "full")
    assert len(recs) == 4 and all(r["correct"] for r in recs)
    rows = {r["category"]: r for r in summarize(recs)}
    assert rows["all"]["accuracy"] == 1.0 and rows["counting"]["n"] == 2
    base = load_run(root / "base")
    assert [r["correct"] for r in sorted(base, key=lambda r: r["item_id"])] == [False, True, False, True]
    assert sum(r["correct"] for r in base) == 2  # ocr "hello" == "HELLO" (büyük/küçük harf), counting_2 yanlış


def test_compare(runs):
    root, _ = runs
    rows = {r["category"]: r for r in compare(load_run(root / "base"), load_run(root / "full"))}
    assert rows["all"]["only_other_correct"] == 2 and rows["all"]["only_base_correct"] == 0


def test_ablation_table(runs):
    root, _ = runs
    rows, contrib, n = ablation.build_table({"baseline": root / "base", "noverif_n6": root / "nv",
                                             "full_n6": root / "full"})
    assert n == 4
    by = {r["config"]: r for r in rows}
    assert by["baseline"]["accuracy"] == 0.5 and by["full_n6"]["accuracy"] == 1.0
    assert by["noverif_n6"]["accuracy"] == 0.75
    assert by["full_n6"]["verified_share"] == 1.0
    all_row = [c for c in contrib if c["category"] == "all"][0]
    assert all_row["only_other_correct"] == 1 and all_row["N"] == "6"


def test_error_analysis_keeps_labels(runs, tmp_path):
    root, _ = runs
    out = tmp_path / "ea.csv"
    assert error_analysis.main([str(root / "nv"), "--baseline", str(root / "base"), "--out", str(out)]) == 0
    rows = error_analysis.read_csv(out)
    assert [r["item_id"] for r in rows] == ["counting_2"]
    assert rows[0]["baseline_cevabı"].startswith("A") and rows[0]["gold"] == "B (2)"
    rows[0]["hata_tipi"] = "planner_mantık_hatası"
    error_analysis.write_csv(out, rows)
    error_analysis.main([str(root / "nv"), "--out", str(out)])
    assert error_analysis.read_csv(out)[0]["hata_tipi"] == "planner_mantık_hatası"
    assert "| planner_mantık_hatası | 1 | 1 |" in error_analysis.summarize_labels(error_analysis.read_csv(out))


def test_auto_hint_flags_false_accept_and_false_reject():
    it = _item(9, "counting", "B", {"A": "1", "B": "2"})
    steps = [asdict(Step(0, "", "answer", {"answer": "B"}, "", verifier=VerifyResult(False, "no"))),
             asdict(Step(1, "", "answer", {"answer": "A"}, "", verifier=VerifyResult(True, "ok")))]
    rec = {"item": it, "steps": steps, "stopped_by": "verified", "n_tool_calls": 0}
    h = error_analysis.auto_hint(rec)
    assert "verifier_yanlış_onay" in h and "verifier_yanlış_ret" in h and "hiç araç" in h


def test_verifier_stats(runs):
    root, _ = runs
    decs = verifier_stats.collect(load_run(root / "full"))
    rows = {r["category"]: r for r in verifier_stats.table(decs)}
    c = rows["counting"]
    # counting_2: aday A (yanlış) reddedildi + öneri B (gold); sonra B onaylandı
    assert c["true_reject"] == 1 and c["true_accept"] == 1 and c["false_accept"] == 0
    assert c["suggestion_hits"] == "1/1"


def test_cost_report_summarize_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    recs = [{"time": "2026-12-05T10:00", "model": "m", "tag": "planner:ocr_1:s1", "ok": True, "input_tokens": 100,
             "output_tokens": 10, "cost_usd": 0.5, "cached": False},
            {"time": "2026-12-05T10:01", "model": "m", "tag": "planner:ocr_1:s2", "ok": True, "input_tokens": 100,
             "output_tokens": 10, "cost_usd": 0.5, "cached": True},
            {"time": "2026-12-05T10:02", "model": "m", "tag": "verifier_ocr_region", "ok": False, "error": "x"}]
    log.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    s = cost_report.summarize_log(log)
    assert s["total"]["calls"] == 2 and s["total"]["cached"] == 1 and s["total"]["errors"] == 1
    assert s["total"]["cost_usd"] == pytest.approx(0.5)  # önbellekten gelen ücretsiz
    assert set(s["by_kind"]) == {"planner", "verifier_ocr_region"}
    assert cost_report.summarize_log(log, since="2026-12-05T10:01")["total"]["calls"] == 1


def test_cost_estimate_scales_with_steps():
    from common.config import load_config
    from common.splits import select_items
    items = select_items("dev", ["ocr"], limit=3)
    cfg = load_config()
    b = cost_report.estimate_items(items, "baseline", cfg, 6)
    a2 = cost_report.estimate_items(items, "agent", cfg, 2)
    a8 = cost_report.estimate_items(items, "agent", cfg, 8)
    assert b["items"] == 3 and b["calls"] == 3
    assert b["in"] < a2["in"] < a8["in"]  # yerel modelde fiyat 0 olabilir: token sayısı karşılaştırılır


def test_chance_subgroup_and_toolchain(tmp_path):
    from eval import toolchain_analysis
    from eval.metrics import summarize_subgroups
    w = TraceWriter("tc", str(tmp_path / "runs"))
    mc = Item("chart_1", "", "q?", "A", "chart", {"options": {k: k for k in "ABCD"},
                                                  "gt_toolchain": ["Convert Color", "Binarize", "Draw Contours"]})
    zh = Item("ocr_1", "", "mirrored?", "天", "ocr", {"gt_toolchain": ["Flip", "Crop"]})
    en = Item("ocr_2", "", "read", "abc", "ocr", {})
    _write(w, mc, "A", [Step(0, "", "convert_color", {"mode": "gray"}, "ok"),
                        Step(1, "", "threshold", {"method": "otsu"}, "ok"),
                        Step(2, "", "answer", {"answer": "A"}, "")])
    _write(w, zh, "天", [Step(0, "", "rotate", {"flip": "horizontal", "angle": 0}, "ok"),
                         Step(1, "", "ocr", {}, "ok"), Step(2, "", "answer", {"answer": "天"}, "")])
    _write(w, en, "x")
    recs = load_run(tmp_path / "runs" / "tc")
    rows = {r["category"]: r for r in summarize(recs)}
    assert rows["chart"]["chance"] == pytest.approx(0.25) and rows["ocr"]["chance"] == 0
    assert rows["ocr"]["no_tool_share"] == pytest.approx(0.5)
    subs = {r["category"]: r for r in summarize_subgroups(recs)}
    assert set(subs) == {"ocr_cjk", "ocr_latin"} and subs["ocr_cjk"]["accuracy"] == 1.0
    tc = {r["item_id"]: r for r in (toolchain_analysis.item_row(x) for x in recs) if r}
    assert set(tc) == {"chart_1", "ocr_1"}
    assert tc["chart_1"]["recall"] == pytest.approx(2 / 3) and tc["chart_1"]["missed"] == ["contours"]
    assert tc["ocr_1"]["used"] == ["flip"] and tc["ocr_1"]["n_ocr_calls"] == 1
    assert toolchain_analysis.main([str(tmp_path / "runs" / "tc"), "--csv"]) == 0
