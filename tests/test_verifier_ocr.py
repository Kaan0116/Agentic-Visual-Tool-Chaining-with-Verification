"""verifiers/ocr.py testleri: sentetik görseller, gerçek OCR motoru (kurulu değilse atlanır)."""
import cv2
import numpy as np
import pytest

from common.types import Item, Step
from tools.ocr import available_engines
from verifiers.ocr import (OCRVerifier, best_window, is_strict, regions_from_trace, transforms_for)
from verifiers.registry import get_verifier

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")


@pytest.fixture(autouse=True)
def _pixel_frame():
    """Buradaki sahte LLM kutuları piksel cinsinden (config.yaml varsayılanı norm1000). norm1000 testi:
    test_locate_region_norm1000_scales_relative_box."""
    from common.config import runtime_overrides
    with runtime_overrides({"verifiers": {"coord_frame": "pixel"}}):
        yield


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

def _locating_llm(tmp_path, box):
    from tests.mocks import mock_llm
    x1, y1, x2, y2 = box
    llm, resp = mock_llm([f'{{"found": true, "x1": {x1}, "y1": {y1}, "x2": {x2}, "y2": {y2}}}'] * 4, tmp_path)
    return llm, resp


LINE1, LINE2 = (20, 30, 690, 90), (20, 100, 690, 160)  # text_img'deki 1. ve 2. satırın bölgesi


@needs_ocr
def test_accepts_text_in_the_region_the_question_points_to(tmp_path):
    img = text_img(["TOTAL CALORIES 130", "VISIT EXAMPLE.ORG"])
    llm, resp = _locating_llm(tmp_path / "a", LINE1)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("How many calories?"), img, "130", [])
    assert r.ok, r.reason
    assert "130" not in resp.prompts[0][1]  # aday LLM'e gösterilmez
    llm, _ = _locating_llm(tmp_path / "b", LINE2)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("Which website?"), img, "example.org", [])
    assert r.ok, r.reason  # harf büyüklüğü fark etmez


@needs_ocr
def test_text_elsewhere_in_the_image_is_not_accepted(tmp_path):
    """Gözden geçirmede bulunan yanlış onay: planner yanlış satırı okursa, o metin de görselde vardır."""
    img = text_img(["TOTAL CALORIES 130", "VISIT EXAMPLE.ORG"])
    llm, _ = _locating_llm(tmp_path, LINE1)  # soru 1. satırı gösteriyor
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("How many calories?"), img, "EXAMPLE.ORG", [])
    assert not r.ok and r.evidence.get("unverifiable") and "not in the region" in r.reason
    r = OCRVerifier(use_llm_region=False).verify(item(), img, "130", [])  # konum bilinmiyor: onay yok
    assert not r.ok and r.evidence.get("unverifiable")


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
def test_mirrored_text_needs_question_hint(tmp_path):
    """Onarım kapalıyken (use_restore=False) ayna yazı yalnızca sorudaki ipucuyla okunur."""
    img = cv2.flip(text_img(["MIRROR TEXT"]), 1)
    llm, _ = _locating_llm(tmp_path, (300, 20, 690, 100))  # aynalı görselde yazının durduğu yer
    assert OCRVerifier(use_llm_region=True, llm=llm, use_restore=False).verify(
        item("This is a left-right mirrored image. What does it say?"), img, "MIRROR TEXT", []).ok


@needs_ocr
def test_small_text_found_via_agent_crop():
    """Büyük görselde küçük yazı: tam görsel okumasında kaçabilir, ajanın kırptığı bölgede okunur."""
    big = np.full((2400, 3200, 3), 255, np.uint8)
    # Etiket ve sayı ayrı yazılır: tek "SERIAL 48213" satırını bazı OCR sürümleri "SERIAL48213" okuyor,
    # bütün-token kuralı (doğru olarak) bunu "48213" saymıyor ve test OCR sürümüne bağlı kalıyordu.
    cv2.putText(big, "SERIAL", (2500, 2200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(big, "48213", (2680, 2200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    trace = [Step(0, "", "crop", {}, "", data={"bbox": [2400, 2100, 3000, 2300], "_produced_image": True})]
    r = OCRVerifier(use_llm_region=False).verify(item(), big, "48213", trace)
    assert any(rd["region"].startswith("crop") and rd["supports"] for rd in r.evidence["readings"])
    # ajanın kendi kırpımı konum kanıtı değil (yanlış yeri kırpmış olabilir): okunur ama onaylanmaz
    assert not r.ok and r.evidence.get("unverifiable")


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
def test_whole_image_region_is_not_location_evidence(tmp_path):
    img = text_img(["TOTAL CALORIES 130"])
    llm, _ = _locating_llm(tmp_path, (0, 0, 700, 220))  # "bölge" = tüm görsel
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("How many calories?"), img, "130", [])
    assert not r.ok and r.evidence.get("unverifiable")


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


def test_best_window_requires_whole_tokens():
    """Bir kelimenin/sayının parçası olan eşleşme birebir sayılmaz (gözden geçirmede bulunan yanlış onay)."""
    assert best_window("12", "report 2012 total")[0] < 1.0
    assert best_window("12", "12.5 kg")[0] < 1.0
    assert best_window("698", "MH02DN6980")[0] < 1.0
    assert best_window("Dumpling", "Dumplings shop")[0] < 1.0
    assert best_window("12", "total: 12 items")[0] == 1.0
    assert best_window("12", "12%")[0] == 1.0
    assert best_window("New York", "New York City")[0] == 1.0
    assert best_window("北京", "北京市欢迎你")[0] == 1.0  # CJK: boşluk yok, sınır aranmaz
    assert best_window("x" * 200, "y" * 5000)[0] == 0.0  # uzun aday: pencere taraması yok


def _fake_reads(texts, conf=0.95):
    return lambda self, it, img, tr, box=None: [
        {"variant": "flip=none,angle=0", "region": f"r{k}", "prep": p, "text": t, "n_lines": 1,
         "_lines": [(t, conf)]} for k, t in enumerate(texts) for p in ("thr", "clahe")]


def test_substring_of_other_text_is_not_accepted(monkeypatch):
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["Founded in 2012"]))
    r = OCRVerifier(use_llm_region=False).verify(item("What year?"), np.zeros((10, 10, 3), np.uint8), "12", [])
    assert not r.ok and r.evidence.get("unverifiable"), r.reason
    assert r.suggested_answer is None  # adayın kendisi "alternatif" olarak önerilmez


def test_punctuation_variant_is_not_rejected(monkeypatch):
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["Season 2019-2020"]))
    r = OCRVerifier(use_llm_region=False).verify(item("Which season?"), np.zeros((10, 10, 3), np.uint8),
                                                 "2019–2020", [])
    assert not (not r.ok and not r.evidence.get("unverifiable")), r.reason  # ret değil
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["Mr Smith"]))
    r = OCRVerifier(use_llm_region=False).verify(item("Who?"), np.zeros((10, 10, 3), np.uint8), "Mr. Smith", [])
    assert r.ok or r.evidence.get("unverifiable"), r.reason


def test_real_alternative_still_rejected(monkeypatch):
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["CALORIES 120"]))
    r = OCRVerifier(use_llm_region=False).verify(item("What word?"), np.zeros((10, 10, 3), np.uint8),
                                                 "CALORIFS", [])
    assert not r.ok and not r.evidence.get("unverifiable") and r.suggested_answer == "CALORIES"


@needs_ocr
def test_full_image_match_inside_located_region_is_accepted(tmp_path, monkeypatch):
    """Bölge kesiti okunamasa da, tüm görselde bulunan eşleşmenin kutusu LLM bölgesinin içindeyse onay."""
    img = text_img(["TOTAL CALORIES 130", "VISIT EXAMPLE.ORG"])
    real = OCRVerifier.readings
    monkeypatch.setattr(OCRVerifier, "readings",
                        lambda self, it, im, tr, box=None: real(self, it, im, tr) if box is None else [])
    llm, _ = _locating_llm(tmp_path / "a", LINE1)
    assert OCRVerifier(use_llm_region=True, llm=llm).verify(item("How many calories?"), img, "130", []).ok
    llm, _ = _locating_llm(tmp_path / "b", LINE2)  # soru 2. satırı gösteriyor: 130 orada değil
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("Which website?"), img, "130", [])
    assert not r.ok and r.evidence.get("unverifiable")


@needs_ocr
def test_positional_question_with_several_lines_in_region_is_unverifiable(tmp_path):
    """ocr_9 tipi: "üçüncü satır" sorusu, bölgede birden çok satır var -> hangi satır olduğu doğrulanamaz."""
    img = text_img(["TOTAL CALORIES 130", "VISIT EXAMPLE.ORG"], size=(500, 900))
    llm, _ = _locating_llm(tmp_path, (20, 30, 690, 160))  # iki satırı da kapsayan (ama görselin küçük bir kısmı)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(item("What is written in the second line?"), img,
                                                          "TOTAL CALORIES 130", [])
    assert not r.ok and r.evidence.get("unverifiable") and "specific row/line" in r.reason


def test_llm_read_truncated_answer_is_not_accepted(tmp_path):
    from tests.mocks import mock_llm

    img = np.full((100, 300, 3), 255, np.uint8)
    llm, _ = mock_llm(['{"found": false}', '{"text": "TOM PALMER"}', '{"text": "TOM PALMER"}'], tmp_path)
    r = OCRVerifier(use_llm_region=True, use_llm_read=True, llm=llm).verify(
        item("Who is the author?"), img, "TOM PALME", [])
    assert not r.ok and r.suggested_answer == "TOM PALMER"


def test_locate_region_norm1000_scales_relative_box(tmp_path):
    from verifiers.locate import locate_region
    img = np.full((500, 2000, 3), 255, np.uint8)  # modele 1568 px'e küçültülerek gider
    llm, resp = _locating_llm(tmp_path, (100, 200, 300, 400))  # 0-1000 göreli
    box, info = locate_region(llm, img, "q", frame="norm1000")
    assert info["coord_frame"] == "norm1000"
    # 0-1000 -> piksel: x * 2000/1000, y * 500/1000; üstüne %15 + kısa kenarın %1'i kenar payı
    x1, y1, x2, y2 = 200, 100, 600, 200
    px, py = 0.15 * (x2 - x1) + 5, 0.15 * (y2 - y1) + 5
    assert box == [int(x1 - px), int(y1 - py), int(x2 + px), int(y2 + py)]
    assert "0-1000 relative" in resp.prompts[0][1]
    # piksel çerçevesinde kutu, modelin gördüğü (1568x392) görselin pikseli sayılır
    llm2, resp2 = _locating_llm(tmp_path / "p", (100, 200, 300, 400))
    box2, info2 = locate_region(llm2, img, "q", frame="pixel")
    assert info2["coord_frame"] == "pixel" and "1568x392 px" in resp2.prompts[0][1]
