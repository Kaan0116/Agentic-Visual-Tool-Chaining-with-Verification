"""verifiers/ocr.py testleri: sentetik görseller, gerçek OCR motoru (kurulu değilse atlanır)."""
import cv2
import numpy as np
import pytest

from common.types import Item, Step
from tools.ocr import available_engines
from verifiers.ocr import (OCRVerifier, best_window, is_strict, regions_from_trace, transforms_for)
from verifiers.registry import get_verifier

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")


def item(question="What does the sign say?"):
    return Item(id="ocr_t", image_path="x.jpg", question=question, answer="", category="ocr")


def text_img(lines, size=(220, 700), scale=1.6, thick=3):
    img = np.full((*size, 3), 255, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (30, 70 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return img


# ---------- saf fonksiyonlar (OCR'sız)

def test_best_window():
    assert best_window("130", "Calories 130 per serving") == (1.0, "130")
    assert best_window("dodgers.com", "Visit DODGERS.COM today")[1] == "DODGERS.COM"  # orijinal harf büyüklüğü
    sim, w = best_window("MH02DN6980", "MH02p.6980")
    assert sim >= 0.7 and w.startswith("MH02")
    assert best_window("1,234", "Total: 1,234 units")[0] == 1.0
    assert best_window("1234", "Total: 1,234 units")[0] == 1.0
    assert best_window("天", "天气很好")[0] == 1.0
    assert best_window("x", "")[0] == 0.0


def test_is_strict():
    assert is_strict("130") and is_strict("12.5%") and is_strict("own") and is_strict("天")
    assert not is_strict("dodgers.com")


def test_regions_from_trace_maps_crops_back():
    steps = [
        Step(0, "", "crop", {"x1": 100, "y1": 50, "x2": 300, "y2": 150}, "", data={"bbox": [100, 50, 300, 150], "_produced_image": True}),
        Step(1, "", "resize", {"scale": 2}, "", data={"scale": 2.0, "_produced_image": True}),
        Step(2, "", "threshold", {"method": "otsu"}, "", data={"_produced_image": True}),
        Step(3, "", "crop", {"x1": 40, "y1": 20, "x2": 200, "y2": 100}, "", data={"bbox": [40, 20, 200, 100], "_produced_image": True}),
        Step(4, "", "ocr", {}, "", data={"lines": []}),  # görsel üretmez, eşlemeyi bozmaz
    ]
    # ikinci crop 2x büyütülmüş görselde: orijinalde (100+20, 50+10)-(100+100, 50+50)
    assert regions_from_trace(steps, 1000, 800) == [[100, 50, 300, 150], [120, 60, 200, 100]]


def test_regions_from_trace_unknown_after_rotate_and_source_original():
    steps = [
        Step(0, "", "rotate", {"angle": 15}, "", data={"_produced_image": True}),
        Step(1, "", "crop", {}, "", data={"bbox": [0, 0, 50, 50], "_produced_image": True}),  # eşleme bilinmiyor
        Step(2, "", "crop", {"source": "original"}, "", data={"bbox": [10, 10, 60, 60], "_produced_image": True}),
    ]
    assert regions_from_trace(steps, 100, 100) == [[10, 10, 60, 60]]


def test_transforms_from_question_and_trace():
    assert transforms_for("Read the sign", []) == [("none", 0.0)]
    assert ("horizontal", 0.0) in transforms_for("This is a left-right mirrored image. ...", [])
    trace = [Step(0, "", "rotate", {"angle": 90, "flip": "none"}, "", data={"_produced_image": True})]
    assert transforms_for("q", trace) == [("none", 0.0), ("none", 90.0)]


def test_registry_finds_ocr_verifier():
    assert isinstance(get_verifier("ocr"), OCRVerifier)


# ---------- OCR'lı uçtan uca

@needs_ocr
def test_accepts_text_present():
    img = text_img(["TOTAL CALORIES 130", "VISIT EXAMPLE.ORG"])
    v = OCRVerifier(use_llm_region=False)
    r = v.verify(item(), img, "130", [])
    assert r.ok, r.reason
    r = v.verify(item(), img, "example.org", [])  # harf büyüklüğü fark etmez
    assert r.ok, r.reason


@needs_ocr
def test_rejects_with_suggestion_when_readings_agree():
    img = text_img(["TOTAL CALORIES 130"])
    r = OCRVerifier(use_llm_region=False).verify(item(), img, "CALORIFS", [])  # benzer ama farklı
    assert not r.ok and not r.evidence.get("unverifiable")
    assert r.suggested_answer and r.suggested_answer.upper() == "CALORIES"


@needs_ocr
def test_unverifiable_when_nothing_similar():
    img = text_img(["TOTAL CALORIES 130"])
    r = OCRVerifier(use_llm_region=False).verify(item(), img, "ZEBRA", [])
    assert not r.ok and r.evidence.get("unverifiable") is True
    assert r.reason.startswith("unverifiable")


@needs_ocr
def test_wrong_number_is_not_accepted():
    img = text_img(["TOTAL CALORIES 130"])
    r = OCRVerifier(use_llm_region=False).verify(item(), img, "180", [])
    assert not r.ok


@needs_ocr
def test_mirrored_text_needs_question_hint():
    img = cv2.flip(text_img(["MIRROR TEXT"]), 1)
    assert OCRVerifier(use_llm_region=False).verify(item("This is a left-right mirrored image. What does it say?"), img,
                                "MIRROR TEXT", []).ok


@needs_ocr
def test_small_text_found_via_agent_crop():
    """Büyük görselde küçük yazı: tam görsel okumasında kaçabilir, ajanın kırptığı bölgede okunur."""
    big = np.full((2400, 3200, 3), 255, np.uint8)
    cv2.putText(big, "SERIAL 48213", (2500, 2200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    trace = [Step(0, "", "crop", {}, "", data={"bbox": [2400, 2100, 3000, 2300], "_produced_image": True})]
    r = OCRVerifier(use_llm_region=False).verify(item(), big, "48213", trace)
    assert r.ok, r.reason
    assert any(rd["region"].startswith("crop") and rd["supports"] for rd in r.evidence["readings"])


@needs_ocr
def test_llm_region_reads_text_when_cheap_readings_miss(tmp_path, monkeypatch):
    """Ucuz okumalar (tüm görsel + trace kırpımları) adayı bulamazsa LLM bölgeyi GÖRDÜĞÜ görselin
    pikselinde gösterir; verifier ölçekleyip kırpar ve okur. LLM'e aday cevap gösterilmez."""
    from tests.mocks import mock_llm

    big = np.full((2400, 3200, 3), 255, np.uint8)
    cv2.putText(big, "SERIAL 48213", (2500, 2200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    real = OCRVerifier.readings
    # gerçek görsellerde sık görülen durum: tüm görsel okuması metni kaçırır
    monkeypatch.setattr(OCRVerifier, "readings",
                        lambda self, it, img, tr, box=None: [] if box is None else real(self, it, img, tr, box))
    # gönderilen görsel 1568x1176 (ölçek 0.49): yazı orijinalde ~(2500,2180)-(2720,2205)
    llm, resp = mock_llm(['{"found": true, "x1": 1215, "y1": 1050, "x2": 1345, "y2": 1095}'], tmp_path)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("What is the serial number?"), big, "48213", [])
    assert r.ok, r.reason
    assert r.evidence["llm_region"]["sent_size"] == [1568, 1176]
    box = r.evidence["llm_region"]["box"]  # 3200/1568 ölçeğiyle geri çevrilmiş, kenar paylı
    assert box[0] < 2500 and box[2] > 2700 and box[1] < 2180 and box[3] > 2205
    assert any(rd["region"].startswith("llm") and rd["supports"] for rd in r.evidence["readings"])
    system, prompt, n_images = resp.prompts[0]
    assert "48213" not in prompt and "What is the serial number?" in prompt and n_images == 1


@needs_ocr
def test_llm_not_called_when_cheap_readings_suffice(tmp_path):
    from tests.mocks import mock_llm

    llm, resp = mock_llm(['{"found": false}'], tmp_path)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item(), text_img(["TOTAL CALORIES 130"]), "130", [])
    assert r.ok and resp.prompts == []  # maliyet yok


def test_llm_region_failure_is_not_fatal(tmp_path):
    from tests.mocks import mock_llm

    llm, _ = mock_llm(["not json at all"] * 3, tmp_path)
    img = np.full((100, 300, 3), 255, np.uint8)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item(), img, "HELLO", [])
    assert not r.ok and r.evidence.get("unverifiable") and "error" in r.evidence["llm_region"]


@needs_ocr
def test_near_match_is_unverifiable_not_accepted():
    """Gerçek veride görülen yanlış onay: OCR gold metni okur, tek harfi bozuk aday %90+ benzer kalır."""
    img = text_img(["NIKOLAIKIRCHE"])
    r = OCRVerifier(use_llm_region=False, confident=0.99).verify(item(), img, "NIKOLALKIRCHE", [])
    assert not r.ok and r.evidence.get("unverifiable") is True


@needs_ocr
def test_single_character_presence_is_not_evidence():
    img = text_img(["X MARKS THE SPOT"])
    r = OCRVerifier(use_llm_region=False).verify(item("What is the first character?"), img, "X", [])
    assert not r.ok and r.evidence.get("unverifiable") is True


def test_llm_read_two_agreeing_readings(tmp_path):
    """Ablation seçeneği: OCR karar veremezse LLM iki kırpımdan okur; aday LLM'e gösterilmez."""
    from tests.mocks import mock_llm

    img = np.full((100, 300, 3), 255, np.uint8)  # OCR'ın okuyacağı bir şey yok -> doğrulanamadı -> LLM okur
    llm, resp = mock_llm(['{"found": false}', '{"text": "MH02DN6980"}', '{"text": "MH02DN6980"}'], tmp_path)
    v = OCRVerifier(use_llm_region=True, use_llm_read=True, llm=llm)
    r = v.verify(item("What is the plate number?"), img, "MH02DN6980", [])
    assert r.ok and "two LLM readings" in r.reason
    assert all("MH02DN6980" not in p[1] for p in resp.prompts)  # aday hiçbir istemde yok
    llm2, _ = mock_llm(['{"found": false}', '{"text": "MH02DN6980"}', '{"text": "MH02DN6980"}'], tmp_path / "b")
    r = OCRVerifier(use_llm_region=True, use_llm_read=True, llm=llm2).verify(
        item("What is the plate number?"), img, "MH02PN6980", [])
    assert not r.ok and r.suggested_answer == "MH02DN6980"


def test_llm_read_disagreement_is_unverifiable(tmp_path):
    from tests.mocks import mock_llm

    img = np.full((100, 300, 3), 255, np.uint8)
    llm, _ = mock_llm(['{"found": false}', '{"text": "ABC123"}', '{"text": "XYZ789"}'], tmp_path)
    r = OCRVerifier(use_llm_region=True, use_llm_read=True, llm=llm).verify(item("q"), img, "ABC123", [])
    assert not r.ok and r.evidence.get("unverifiable") and "disagree" in r.reason


def test_llm_read_off_by_default():
    assert OCRVerifier(use_llm_region=False).use_llm_read is False
