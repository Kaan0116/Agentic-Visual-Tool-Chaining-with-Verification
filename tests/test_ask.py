"""agent.ask: kategori yönlendirme, girdi işleme, JSON çıktı ve mock ile uçtan uca koşu."""
import json

import cv2
import numpy as np
import pytest
import yaml

from agent import ask as A
from agent.ask import (InputError, ask, clean_question, load_user_image, main, normalize_image, parse_options,
                       route_by_rules, route_category)
from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.trace import load_trace
from common.config import load_config
from tests.mocks import MockCountTool, MockCountVerifier, MockCropTool, mock_llm

CALL_COUNT = {"thought": "count", "action": "call_tool", "tool": "count_blobs", "params": {"threshold": 128}}


def _png(tmp_path, name="img.png", img=None):
    if img is None:
        img = np.full((60, 80, 3), 255, np.uint8)
        img[10:20, 10:20] = 0
    p = tmp_path / name
    ok, buf = cv2.imencode(p.suffix, img)
    assert ok
    buf.tofile(str(p))
    return p


def _agent(tmp_path, responses, verifier=None, save_trace=False, **acfg):
    llm, resp = mock_llm(responses, tmp_path)
    agent = Agent(llm=llm, executor=ToolExecutor([MockCountTool(7), MockCropTool()]),
                  verifier_lookup=lambda c: verifier,
                  config={"agent": {"runs_dir": str(tmp_path / "runs"), **acfg}}, run_id="ask_test",
                  save_trace=save_trace)
    return agent, resp


# ------------------------------------------------------------------ yönlendirme
@pytest.mark.parametrize("question,expected", [
    ("How many apples are on the table?", "counting"),
    ("Please count the people in this photo.", "counting"),
    ("Count the total number of screws.", "counting"),
    ("What is written on the sign?", "ocr"),
    ("What is the license plate number of the white van?", "ocr"),
    ("How much did it cost in total?", "ocr"),
    ("Who is the sender of this invoice?", "ocr"),
    ("According to the chart, what is the value of the green bar?", "chart"),
    ("What is the proportion of rent in the budget?", "chart"),
    ("Please count the exact number of blue data points in the chart.", "chart"),  # grafik sözcüğü baskın
    ("Based on the graph, how many units were sold in 2021?", "chart"),
    ("Fotoğrafta kaç tane kuş var?", "counting"),
    ("Tabelada ne yazıyor?", "ocr"),
])
def test_rules_route(question, expected):
    r = route_category(question)
    assert (r.category, r.source) == (expected, "rule") and r.reason


@pytest.mark.parametrize("question", [
    "What color is the car?",
    "Is the person wearing a hat?",
    "Describe the image.",
    "What is the calorie count of this snack?",  # "count" isim: sayma sorusu değil
    "How many days did the trip take?",  # zaman birimi: nesne sayımı değil
    "What is the name of the first person counting from the top?",  # ocr ama "counting" tuzağı: counting OLMAMALI
])
def test_rules_do_not_misroute(question):
    r = route_category(question)  # llm yok
    assert r.category != "counting" and r.category in ("general", "ocr")
    if route_by_rules(question) is None:
        assert (r.category, r.source) == ("general", "default")


def test_explicit_category_and_bad_category():
    assert route_category("How many apples?", category="ocr").label().startswith("ocr (user")
    assert route_category("anything", category="general").category == "general"
    with pytest.raises(InputError):
        route_category("q", category="video")


def test_llm_fallback_only_when_rules_are_unsure(tmp_path):
    llm, resp = mock_llm([{"category": "chart"}], tmp_path)
    r = route_category("How many apples are in the bowl?", llm=llm)
    assert r.source == "rule" and not resp.prompts  # kural yettiyse LLM çağrılmaz
    r = route_category("What is the profit of the second store?", {"A": "10", "B": "12"}, llm=llm)
    assert (r.category, r.source, r.n_calls) == ("chart", "llm", 1)
    system, prompt, n_images = resp.prompts[0]
    assert n_images == 0 and "second store" in prompt and "A. 10" in prompt  # yalnız metin, şıklar dahil
    # geçersiz kategori cevabı -> general
    bad, _ = mock_llm([{"category": "video"}], tmp_path)
    assert route_category("What is the profit of the second store?", llm=bad).category == "general"
    junk, _ = mock_llm(["not json at all"], tmp_path)
    r = route_category("What is the profit of the second store?", llm=junk)
    assert (r.category, r.source) == ("general", "default")


def test_router_on_dev_split_has_no_harmful_misroutes():
    """Kurallar dev sorularında: yanlış uzmanlığa yönlendirme yok (belirsizler general'a düşer)."""
    m = A.measure_router("dev")
    wrong = [(i, g, p) for i, g, p, _ in m["rows"] if p not in (g, "general")]
    exact = sum(g == p for _, g, p, _ in m["rows"])
    assert not wrong and exact / m["n"] >= 0.8
    with pytest.raises(ValueError):
        A.measure_router("test")


# ------------------------------------------------------------------ girdi
def test_parse_options():
    assert parse_options("A=3,B=7, C=9") == {"A": "3", "B": "7", "C": "9"}
    assert parse_options("A: 2.0 million; B: 1,800") == {"A": "2.0 million", "B": "1,800"}
    assert parse_options("b) dog\na) cat") == {"A": "cat", "B": "dog"}
    assert parse_options("red, green, blue") == {"A": "red", "B": "green", "C": "blue"}
    assert parse_options("") == {} and parse_options(None) == {}
    for bad in ("A=3", "A=1,A=2", "A=,B=2", "1,2,3,4,5"):
        with pytest.raises(InputError) as e:
            parse_options(bad)
        assert e.value.code == "bad_options"


def test_empty_question():
    assert clean_question("  How   many?\n") == "How many?"
    for q in ("", "   \n", None):
        with pytest.raises(InputError) as e:
            clean_question(q)
        assert e.value.code == "empty_question"


def test_load_errors(tmp_path):
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "broken.jpg").write_bytes(b"this is not a jpeg")
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4 fake")
    cases = {"nope.png": "file_not_found", "empty.png": "empty_file", "broken.jpg": "unsupported_format",
             "doc.pdf": "unsupported_format"}
    for name, code in cases.items():
        with pytest.raises(InputError) as e:
            load_user_image(tmp_path / name)
        assert e.value.code == code, name
    assert "PDF" in str(e.value)  # biçime özel öneri
    with pytest.raises(InputError) as e:
        load_user_image(tmp_path)
    assert e.value.code == "not_a_file"
    with pytest.raises(InputError) as e:
        load_user_image(_png(tmp_path, "tiny.png", np.zeros((3, 3, 3), np.uint8)))
    assert e.value.code == "image_too_small"


def test_load_grayscale_alpha_16bit(tmp_path):
    gray = np.full((40, 50), 128, np.uint8)
    img, info = load_user_image(_png(tmp_path, "gray.png", gray))
    assert img.shape == (40, 50, 3) and img.dtype == np.uint8 and int(img[0, 0, 0]) == 128

    rgba = np.zeros((40, 50, 4), np.uint8)  # tamamen saydam siyah zemin + opak kırmızı kare (BGRA)
    rgba[10:30, 10:30] = (0, 0, 255, 255)
    img, info = load_user_image(_png(tmp_path, "alpha.png", rgba))
    assert img.shape == (40, 50, 3) and img[0, 0].tolist() == [255, 255, 255] and img[20, 20].tolist() == [0, 0, 255]
    assert any("alfa" in n for n in info["notes"])

    g16 = np.full((40, 50), 40000, np.uint16)
    img, info = load_user_image(_png(tmp_path, "g16.png", g16))
    assert img.shape == (40, 50, 3) and img.dtype == np.uint8 and abs(int(img[0, 0, 0]) - 156) <= 1
    assert any("8-bit" in n for n in info["notes"])

    f = normalize_image(np.full((20, 20), 0.5, np.float32))
    assert f.dtype == np.uint8 and f.shape == (20, 20, 3) and 126 <= int(f[0, 0, 0]) <= 128


def test_load_huge_image_is_downscaled(tmp_path):
    big = np.full((300, 5000, 3), 200, np.uint8)
    img, info = load_user_image(_png(tmp_path, "big.png", big))
    assert max(img.shape[:2]) == A.MAX_SIDE and info["width"] == A.MAX_SIDE
    assert any("5000x300" in n and "küçültüldü" in n for n in info["notes"])
    small, _ = load_user_image(_png(tmp_path, "big2.png", big), max_side=1000)
    assert small.shape[1] == 1000


def test_exif_orientation_is_applied(tmp_path):
    pil = pytest.importorskip("PIL.Image")
    rgb = np.zeros((40, 80, 3), np.uint8)  # yatay (80x40); sol üst çeyrek kırmızı
    rgb[:20, :40] = (255, 0, 0)
    im = pil.fromarray(rgb)
    exif = im.getexif()
    exif[0x0112] = 6  # telefon dik tutulmuş: görüntülerken saat yönünde 90° çevir
    p = tmp_path / "phone.jpg"
    im.save(p, exif=exif, quality=95)
    img, info = load_user_image(p)
    assert img.shape[:2] == (80, 40)  # dik
    assert img[5, 35, 2] > 200 and img[5, 5, 2] < 50  # kırmızı çeyrek sağ üste geldi (BGR)
    assert any("EXIF" in n for n in info["notes"])


def test_non_ascii_path(tmp_path):
    d = tmp_path / "görseller çöp"
    d.mkdir()
    img, info = load_user_image(_png(d, "fiş_ğü.png"))
    assert img.shape == (60, 80, 3)


# ------------------------------------------------------------------ uçtan uca (mock)
def test_ask_counting_with_verifier_and_trace(tmp_path):
    agent, resp = _agent(tmp_path, [CALL_COUNT, {"thought": "guess", "action": "answer", "answer": "6"},
                                    {"thought": "fix", "action": "answer", "answer": "7"}],
                         verifier=MockCountVerifier(), save_trace=True)
    res = ask(_png(tmp_path), "How many dark squares are in the picture?", agent=agent)
    assert res.ok and res.answer == "7" and res.route.category == "counting" and res.route.source == "rule"
    assert res.result.stopped_by == "verified" and len(resp.prompts) == 3  # yönlendirme LLM çağırmadı
    d = res.to_dict()
    json.dumps(d)  # seri hale getirilebilir
    assert d["answer"] == "7" and d["verified"] and d["category"] == "counting" and d["n_llm_calls"] == 3
    assert [s["tool"] for s in d["steps"]] == ["count_blobs", "answer", "answer"]
    assert [s["verifier"] and s["verifier"]["verdict"] for s in d["steps"]] == [None, "rejected", "accepted"]
    assert d["image"]["width"] == 80 and d["cost_usd"] > 0
    # trace + girdi görseli
    item, result = load_trace(tmp_path / "runs" / "ask_test" / f"{res.result.item_id}.json")
    assert item.category == "counting" and item.answer == "" and result.final_answer == "7"
    assert (tmp_path / "runs" / "ask_test" / "input.png").exists()
    text = A.format_text(res)
    assert "Cevap: 7" in text and "ONAY" in text and "RED" in text and "count_blobs" in text and "Trace:" in text


def test_ask_general_has_no_verifier_and_all_tools(tmp_path):
    """general: verifier çağrılmaz; tools_by_category'de anahtarı olmadığı için tüm araçlar görünür."""
    class Boom(MockCountVerifier):
        def verify(self, *a, **k):
            raise AssertionError("general'da verifier çağrılmamalı")

    agent, resp = _agent(tmp_path, [CALL_COUNT, {"thought": "ok", "action": "answer", "answer": "red"}],
                         verifier=Boom(), tools_by_category={"counting": ["crop"], "ocr": ["crop"]})
    res = ask(_png(tmp_path), "What color is the car?", agent=agent, llm_router=False)
    assert (res.route.category, res.route.source) == ("general", "default")
    assert res.answer == "red" and res.result.stopped_by == "planner_stop"
    assert res.result.meta["tools_allowed"] is None and res.result.meta["verifier"] is None
    assert "count_blobs" in resp.prompts[0][1] and "crop" in resp.prompts[0][1]  # ikisi de planner'a gösterildi
    assert res.result.steps[0].tool == "count_blobs" and not res.result.steps[0].error
    assert res.trace_dir is None


def test_ask_options_and_llm_router(tmp_path):
    agent, resp = _agent(tmp_path, [{"category": "counting"}, CALL_COUNT,
                                    {"thought": "t", "action": "answer", "answer": "B"}], verifier=None)
    res = ask(np.zeros((40, 40), np.uint8), "Which answer fits the scene best?", options="A=6,B=7",
              agent=agent, llm=agent.llm, max_steps=3)
    assert res.route.source == "llm" and res.route.category == "counting"
    assert res.answer == "B" and res.to_dict()["answer_text"] == "7" and res.n_calls == 3
    assert "Options:" in resp.prompts[1][1] and "B. 7" in resp.prompts[1][1]
    assert "B  (7)" in A.format_text(res)


def test_ask_input_errors(tmp_path):
    agent, resp = _agent(tmp_path, [{"action": "answer", "answer": "x"}])
    with pytest.raises(InputError):
        ask(_png(tmp_path), "   ", agent=agent)
    with pytest.raises(InputError):
        ask(tmp_path / "missing.jpg", "What is this?", agent=agent)
    with pytest.raises(InputError):
        ask(_png(tmp_path), "What is this?", options="A=1", agent=agent)
    assert not resp.prompts  # hatalı girdide hiç LLM çağrısı yok


# ------------------------------------------------------------------ CLI
def _mock_config(tmp_path, responses):
    cfg = {"llm": {"provider": "mock", "model": "mock", "log_path": None, "cache_dir": None,
                   "mock": {"responses": [r if isinstance(r, str) else json.dumps(r) for r in responses]}},
           "agent": {"draft_first": False, "max_steps": 4, "runs_dir": str(tmp_path / "runs")}}
    p = tmp_path / "mock.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(p)


def test_cli_json_end_to_end(tmp_path, capsys):
    cfg = _mock_config(tmp_path, [
        {"thought": "zoom", "action": "call_tool", "tool": "resize", "params": {"scale": 2}},
        {"thought": "done", "action": "answer", "answer": "blue"}])
    base_provider = load_config()["llm"]["provider"]
    trace = tmp_path / "out" / "trace1"
    code = main([str(_png(tmp_path)), "What color is the square?", "--config", cfg, "--category", "general",
                 "--json", "--save-trace", str(trace)])
    out = capsys.readouterr().out
    d = json.loads(out)  # stdout yalnızca JSON
    assert code == 0 and d["ok"] and d["answer"] == "blue" and d["category"] == "general"
    assert d["route"]["source"] == "user" and d["stopped_by"] == "planner_stop" and d["provider"] == "mock"
    assert [s["tool"] for s in d["steps"]] == ["resize", "answer"] and d["n_tool_calls"] == 1
    assert d["steps"][0]["image_path"] and (trace / d["steps"][0]["image_path"]).exists()
    assert (trace / "input.png").exists() and d["trace_dir"] == str(trace)
    assert len(list(trace.glob("ask_*.json"))) == 1
    assert load_config()["llm"]["provider"] == base_provider  # geçersiz kılma dışarı sızmadı


def test_cli_text_output_auto_route(tmp_path, capsys):
    cfg = _mock_config(tmp_path, [{"thought": "read", "action": "answer", "answer": "HELLO"}])
    code = main([str(_png(tmp_path)), "What is written on the banner?", "--config", cfg, "--no-verifier"])
    out = capsys.readouterr().out
    assert code == 0 and "Cevap: HELLO" in out and "Kategori: ocr (rule" in out and "Maliyet: $" in out
    assert not (tmp_path / "runs").exists()  # --save-trace yoksa diske trace yazılmaz


def test_cli_input_errors_exit_2(tmp_path, capsys):
    cfg = _mock_config(tmp_path, [{"action": "answer", "answer": "x"}])
    img = str(_png(tmp_path))
    assert main([str(tmp_path / "yok.png"), "What?", "--config", cfg]) == 2
    assert "bulunamadı" in capsys.readouterr().err
    assert main([img, "  ", "--config", cfg]) == 2
    assert "Soru boş" in capsys.readouterr().err
    assert main([img, "What?", "--options", "A=1", "--config", cfg]) == 2
    assert main([img, "What?", "--max-steps", "0", "--config", cfg]) == 2
    assert main([img, "What?", "--config", str(tmp_path / "none.yaml")]) == 2
    capsys.readouterr()
    (tmp_path / "bad.jpg").write_bytes(b"xx")
    assert main([str(tmp_path / "bad.jpg"), "What?", "--config", cfg, "--json"]) == 2
    cap = capsys.readouterr()
    d = json.loads(cap.out)
    assert d == {"ok": False, "error": {"code": "unsupported_format", "message": d["error"]["message"]}}
    with pytest.raises(SystemExit) as e:  # argparse: eksik argüman / geçersiz kategori
        main([img, "What?", "--category", "video"])
    assert e.value.code == 2


def test_cli_runtime_error_exit_1(tmp_path, capsys):
    """LLM kalıcı hata verirse: cevap yok -> çıkış 1, JSON'da ok=false ve uyarı."""
    cfg = _mock_config(tmp_path, ["this is not json", "still not json", "nope", "nope"])
    code = main([str(_png(tmp_path)), "What color is it?", "--config", cfg, "--category", "general", "--json",
                 "--max-steps", "1"])
    d = json.loads(capsys.readouterr().out)
    assert code == 1 and d["ok"] is False and d["answer"] == ""
