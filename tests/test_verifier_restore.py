"""verifiers/restore.py ve onarımın verifier'lara bağlanması: sentetik görseller, API çağrısı yok.
Yönelim testleri gerçek OCR motorunu kullanır (kurulu değilse atlanır)."""
import json

import cv2
import numpy as np
import pytest

from common.types import Item, Step
from tests.mocks import mock_llm
from tools.ocr import available_engines
from verifiers.chart import ChartVerifier, unlinked_literals
from verifiers.chart_extract import Axis, ChartFacts, Mark, is_ordinal_ticks
from verifiers.counting import CountingVerifier
from verifiers.ocr import OCRVerifier, lookalike_key
from verifiers.restore import (Restored, fix_impulse_noise, fix_levels, impulse_fraction, pick_angle, restore,
                               transform)

needs_ocr = pytest.mark.skipif(not available_engines(), reason="OCR motoru kurulu değil")
FONT = cv2.FONT_HERSHEY_SIMPLEX


@pytest.fixture(autouse=True)
def _pixel_frame():
    from common.config import runtime_overrides
    with runtime_overrides({"verifiers": {"coord_frame": "pixel"}}):
        yield


def page(lines=("TOTAL CALORIES 130", "VISIT EXAMPLE.ORG", "SERVING SIZE 2 CUPS"), size=(300, 760)):
    img = np.full((*size, 3), 255, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (30, 70 + i * 80), FONT, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def darken(img, lo=2, hi=14):
    """Görseli [lo, hi] aralığına sıkıştır (pozlaması çok düşük fotoğraf)."""
    return (lo + img.astype(np.float32) / 255 * (hi - lo)).astype(np.uint8)


def salt_pepper(img, frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < frac / 2] = 0
    out[m > 1 - frac / 2] = 255
    return out


def ocr_item(question="What does the sign say?"):
    return Item(id="ocr_t", image_path="x.jpg", question=question, answer="", category="ocr")


def outcome(r):
    return "accept" if r.ok else ("unverifiable" if r.evidence.get("unverifiable") else "reject")


# ---------------------------------------------------------------- fotometrik onarım (OCR'sız)
def test_levels_stretch_only_when_nothing_is_bright():
    img = page()
    out, info = fix_levels(img)
    assert out is img and "gain" not in info                    # normal görsel: dokunulmaz
    dark, info = fix_levels(darken(img))
    assert info["gain"] > 4 and int(dark.max()) > 150 and int(dark.min()) < 30
    pastel = np.full((100, 100, 3), 255, np.uint8)
    pastel[20:80, 20:80] = (200, 220, 240)                      # beyaz zeminde soluk renk: aralık dar ama parlak
    out, info = fix_levels(pastel)
    assert out is pastel and "gain" not in info                 # renkler (renk adları) değişmesin


def test_impulse_noise_is_detected_and_removed_but_thin_lines_are_not_noise():
    clean = page()
    assert impulse_fraction(clean) < 0.004
    grid = np.full((200, 200, 3), 255, np.uint8)
    grid[::40, :] = 0                                           # 1 piksellik ızgara çizgileri: gürültü değil
    grid[:, ::40] = 0
    assert impulse_fraction(grid) < 0.008
    noisy = salt_pepper(np.full((200, 200, 3), 128, np.uint8), 0.2)
    assert impulse_fraction(noisy) > 0.06
    out, info = fix_impulse_noise(noisy, use_ocr=False)
    assert info["median_ksize"] == 5 and float(np.abs(out.astype(int) - 128).mean()) < 10
    out, info = fix_impulse_noise(clean, use_ocr=False)
    assert out is clean and "median_ksize" not in info


def test_ambiguous_noise_is_left_alone_without_ocr_evidence():
    light = salt_pepper(np.full((200, 200, 3), 128, np.uint8), 0.03)
    assert 0.008 <= impulse_fraction(light) < 0.06
    out, info = fix_impulse_noise(light, use_ocr=False)
    assert out is light and "median_ksize" not in info


def test_pick_angle_needs_a_clear_majority():
    assert pick_angle({0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}) == 0
    assert pick_angle({0: 0.1, 90: 0.0, 180: 2.0, 270: 0.0}) == 180
    assert pick_angle({0: 1.0, 90: 0.0, 180: 1.2, 270: 0.0}) == 0     # kararsız: dokunma
    assert pick_angle({0: 0.0, 90: 0.0, 180: 0.1, 270: 0.0}) == 0     # tek kısa satır: kanıt zayıf


def test_box_maps_back_to_the_original_for_every_orientation():
    for flip in ("none", "horizontal"):
        for angle in (0, 90, 180, 270):
            img = np.zeros((40, 70), np.uint8)
            img[5:12, 50:66] = 255
            view = transform(img, flip, angle)
            ys, xs = np.nonzero(view)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            r = Restored(image=view, flip=flip, angle=angle)
            assert r.to_original_box(box, 70, 40) == [50, 5, 66, 12], (flip, angle)


def test_restore_without_text_or_degradation_changes_nothing():
    rng = np.random.default_rng(0)
    photo = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 6)
    photo = cv2.normalize(photo, None, 0, 255, cv2.NORM_MINMAX)
    photo[:20, :20], photo[-20:, -20:] = 255, 0                 # tam parlaklık aralığı
    r = restore(photo, orientation=False)
    assert not r.changed and r.image is photo and not r.geometric


# ---------------------------------------------------------------- yönelim (gerçek OCR)
@needs_ocr
@pytest.mark.parametrize("flip,angle", [("none", 0), ("none", 90), ("none", 180), ("none", 270),
                                        ("horizontal", 0), ("horizontal", 180)])
def test_orientation_is_recovered(flip, angle):
    upright = page()
    degraded = transform(upright, flip, angle)       # bilinen bir bozma uygula
    r = restore(degraded)
    assert r.image.shape == upright.shape
    assert float(np.abs(r.image.astype(int) - upright.astype(int)).mean()) < 1.0, (flip, angle, r.steps, r.info)
    assert r.geometric == ((flip, angle) != ("none", 0))


@needs_ocr
def test_dark_mirrored_page_is_restored():
    upright = page()
    r = restore(darken(cv2.flip(upright, 1)))
    assert r.flip == "horizontal" and r.angle == 0 and any(s.startswith("levels") for s in r.steps)
    assert float(r.image.mean()) > 150


# ---------------------------------------------------------------- OCR verifier
def _locating_llm(tmp_path, box):
    x1, y1, x2, y2 = box
    return mock_llm([f'{{"found": true, "x1": {x1}, "y1": {y1}, "x2": {x2}, "y2": {y2}}}'] * 4, tmp_path)


LINE1 = (20, 20, 740, 100)  # page()'in 1. satırı, DİK görselde


@needs_ocr
def test_ocr_verifier_reads_mirrored_text_without_any_hint(tmp_path):
    """Soru ayna demiyor, trace boş: verifier kendi teşhisiyle çevirir. Bölge onarılmış görselde sorulur."""
    img = cv2.flip(page(), 1)
    llm, resp = _locating_llm(tmp_path, LINE1)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(ocr_item("How many calories?"), img, "130", [])
    assert r.ok, r.reason
    assert r.evidence["restore"]["flip"] == "horizontal" and "restoration" in r.reason
    assert len(resp.prompts) == 1                    # bölge bir kez soruldu
    off = OCRVerifier(use_llm_region=True, llm=_locating_llm(tmp_path / "b", LINE1)[0], use_restore=False)
    assert outcome(off.verify(ocr_item("How many calories?"), img, "130", [])) == "unverifiable"


@needs_ocr
def test_ocr_verifier_reads_upside_down_dark_text(tmp_path):
    img = darken(transform(page(), "none", 180))
    llm, _ = _locating_llm(tmp_path, LINE1)
    v = OCRVerifier(use_llm_region=True, llm=llm)
    assert v.verify(ocr_item("How many calories?"), img, "130", []).ok
    # yanlış satırdaki metin onarımdan sonra da onaylanmaz
    assert outcome(v.verify(ocr_item("How many calories?"), img, "EXAMPLE.ORG", [])) == "unverifiable"


@needs_ocr
def test_original_view_cannot_reject_when_the_image_was_mirrored(tmp_path, monkeypatch):
    """Aynalı görselin ORİJİNAL hali güvenle ama yanlış okunabilir: o okumadan ret çıkmaz."""
    img = cv2.flip(page(), 1)
    real = OCRVerifier._verify_ocr
    calls = []

    def fake(self, item, image, candidate, trace, region=None):
        calls.append(image.shape)
        if len(calls) == 1:                          # onarılmış görünüm: karar yok
            r = real(self, item, image, "ZZZZQQ", trace)
            assert r.evidence.get("unverifiable")
            return r
        from common.types import VerifyResult        # orijinal görünüm "güvenle" başka bir şey okuyor
        return VerifyResult(ok=False, reason="2 confident OCR readings show 'OEI'", evidence={},
                            suggested_answer="OEI")

    monkeypatch.setattr(OCRVerifier, "_verify_ocr", fake)
    r = OCRVerifier(use_llm_region=False).verify(ocr_item(), img, "130", [])
    assert len(calls) == 2 and outcome(r) == "unverifiable" and r.suggested_answer is None


def _fake_reads(texts, conf=0.95):
    return lambda self, it, img, tr, box=None: [
        {"variant": "flip=none,angle=0", "region": f"r{k}", "prep": p, "text": t, "n_lines": 1,
         "_lines": [(t, conf)]} for k, t in enumerate(texts) for p in ("thr", "clahe")]


def test_lookalike_characters_are_not_counter_evidence(monkeypatch):
    """Plakada D / 0: OCR ikisini ayıramaz. Dev koşularında doğru cevap bu yüzden reddediliyordu."""
    assert lookalike_key("GJ01DY6855") == lookalike_key("GJ010Y6855")
    assert lookalike_key("B8S5") == lookalike_key("8855") and lookalike_key("AB12") != lookalike_key("AC12")
    blank = np.zeros((10, 10, 3), np.uint8)
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["GJ010Y6855"]))
    r = OCRVerifier(use_llm_region=False).verify(ocr_item("What is the plate?"), blank, "GJ01DY6855", [])
    assert outcome(r) == "unverifiable" and r.suggested_answer is None and "look-alike" in r.reason
    # gerçek bir fark (G / 0 değil, 7 / 0) hâlâ reddedilir
    r = OCRVerifier(use_llm_region=False).verify(ocr_item("What is the plate?"), blank, "GJ01DY6875", [])
    assert outcome(r) == "reject" and r.suggested_answer == "GJ010Y6855"


def test_distant_number_is_not_an_alternative(monkeypatch):
    """Sayılarda çok karakteri farklı okuma aynı sayının yanlış okunması değil, başka bir sayıdır."""
    blank = np.zeros((10, 10, 3), np.uint8)
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["Subtotal 8,000.00"]))
    r = OCRVerifier(use_llm_region=False).verify(ocr_item("Total?"), blank, "89,990.00", [])
    assert outcome(r) == "unverifiable" and "another number" in r.reason
    monkeypatch.setattr(OCRVerifier, "readings", _fake_reads(["Total 63,000.00"]))
    r = OCRVerifier(use_llm_region=False).verify(ocr_item("Total?"), blank, "93,000.00", [])
    assert outcome(r) == "reject" and r.suggested_answer == "63000.00"       # tek rakam farkı: yanlış okuma


@needs_ocr
def test_similar_text_outside_the_question_region_does_not_reject(tmp_path):
    """Onay kuralının simetriği: görselin başka yerindeki benzer metin cevabı çürütmez."""
    big = np.full((900, 760, 3), 255, np.uint8)
    big[:300] = page(("TOTAL CALORIES 130", "VISIT EXAMPLE.ORG", "SERVING SIZE 2 CUPS"))
    llm, _ = _locating_llm(tmp_path / "a", (20, 500, 740, 600))      # soru boş bir bölgeyi gösteriyor
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(ocr_item("What is written at the bottom?"), big,
                                                         "CALORIFS", [])
    assert outcome(r) == "unverifiable" and "not in the region" in r.reason, r.reason
    llm, _ = _locating_llm(tmp_path / "b", (20, 20, 740, 100))       # soru o satırı gösteriyor
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(ocr_item("What is the first line?"), big, "CALORIFS", [])
    assert outcome(r) == "reject" and r.suggested_answer.upper() == "CALORIES", r.reason


def test_other_numbers():
    from verifiers.ocr import other_numbers
    assert other_numbers("30", ["Valor energetico 1573 kJ", "Grasas 30 g", "11 g"]) == ["1573", "11"]
    assert other_numbers("020 7150 5309", ["Call 020 7150 5309 today"]) == []       # adayın kendi parçaları
    assert other_numbers("63000", ["Total 63,000.00"]) == []                        # aynı değerin başka yazımı
    assert other_numbers("30", ["130 kcal"]) == ["130"]                             # "30", "130"un parçası değil
    assert other_numbers("130", ["TOTAL CALORIES 130", "serves 4"]) == []           # tek rakam gürültü sayılır


@needs_ocr
def test_number_among_other_numbers_in_the_region_is_not_accepted(tmp_path):
    """Bölge birden çok sayı içeriyorsa (tablo/fiş) adayın orada okunması onu doğrulamaz."""
    img = page(("ENERGY 1573", "FAT 30", "SALT 11"))
    whole = (20, 20, 740, 260)        # LLM üç satırı birden gösteriyor (ama görselin yarısından küçük değil mi?)
    big = np.full((900, 760, 3), 255, np.uint8)
    big[:300] = img                   # bölge görselin 1/3'ü: konum kanıtı sayılır
    llm, _ = _locating_llm(tmp_path / "a", whole)
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(ocr_item("How many calories?"), big, "30", [])
    assert outcome(r) == "unverifiable" and "other numbers" in r.reason, r.reason
    llm, _ = _locating_llm(tmp_path / "b", (20, 20, 740, 95))    # yalnızca ilk satır
    r = OCRVerifier(use_llm_region=True, llm=llm).verify(ocr_item("How many calories?"), big, "1573", [])
    assert r.ok, r.reason


# ---------------------------------------------------------------- chart verifier
def test_ordinal_ticks():
    assert is_ordinal_ticks([1, 2, 3, 4, 5, 6]) and is_ordinal_ticks([1, 2, 4, 5, 6, 7, 8])   # bir etiket kayıp
    assert not is_ordinal_ticks([0, 10, 20, 30]) and not is_ordinal_ticks([0.5, 1.5, 2.5, 3.5])
    assert not is_ordinal_ticks([1, 2, 3])                                                  # çok az etiket


def _facts(ticks, marks, texts=()):
    pos = [100 + 50 * i for i in range(len(ticks))]
    ax = Axis(orient="x", a=1.0, b=0.0, r2=1.0, labels=list(zip(ticks, pos)), cross=20, lo=pos[0], hi=pos[-1])
    return ChartFacts(size=[800, 400], axes=[ax], marks=marks,
                      texts=[{"text": t, "conf": 0.9, "bbox": [0, 0, 10, 10]} for t in texts])


def test_values_read_from_an_ordinal_axis_carry_half_a_unit_of_error():
    bar = Mark(kind="bar", color="red", box=[0, 0, 10, 10], axis=1, lo=1.46, hi=10.48)
    months = dict((v, e) for v, e, k in _facts(list(range(1, 13)), [bar]).tagged_sources() if k == "mark")
    assert months[10.48] == 0.5                       # "10. ayın sonu" mu 10.5 mi: yarım birim belirsiz
    scale = dict((v, e) for v, e, k in _facts([0, 20, 40, 60], [bar]).tagged_sources() if k == "mark")
    assert scale[10.48] == pytest.approx(0.6)         # sürekli eksen: aralığın %1'i


def test_unlinked_literals_are_numbers_that_only_free_text_supports():
    bar = Mark(kind="bar", color="red", box=[0, 0, 10, 10], axis=1, lo=0.0, hi=41.0, label="565")
    facts = _facts([0, 20, 40, 60], [bar], texts=["1.8 million", "565k", "Title 8"])
    tagged = facts.tagged_sources()
    assert unlinked_literals("1.8", tagged, 3) == [1.8]            # yalnızca serbest metinde
    assert unlinked_literals("565 + 41", tagged, 3) == []          # çubuğa bağlı etiket ve eksenden okunan değer
    assert unlinked_literals("41 * 2", tagged, 3) == []            # küçük sabit


@needs_ocr
def test_chart_decision_never_rests_on_an_unlinked_printed_number(tmp_path):
    """Akış/infografik: sayı görselde basılı ama hangi öğeye ait olduğu doğrulanmadı -> ne onay ne ret."""
    img = np.full((520, 760, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 300), (220, 450), (200, 120, 40), -1)   # eksensiz, etiketsiz bir çubuk
    cv2.putText(img, "1.8 million", (420, 120), FONT, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "Processed", (420, 200), FONT, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    opts = {"A": "2.0 million", "B": "1.8 million", "C": "2.1 million", "D": "1.9 million"}
    it = Item(id="chart_t", image_path="x.jpg", question="How many were processed?", answer="", category="chart",
              meta={"options": opts})
    for cand in ("B", "D"):
        llm, _ = mock_llm([json.dumps({"kind": "number", "expression": "1.8"})], tmp_path / cand)
        r = ChartVerifier(llm=llm).verify(it, img, cand, [])
        assert outcome(r) == "unverifiable" and "could not be linked" in r.reason, (cand, r.reason)


@needs_ocr
def test_chart_verifier_restores_an_upside_down_chart(tmp_path):
    from tests.test_verifier_chart import OPTS, bar_chart, _bravo_value
    from tests.test_verifier_chart import item as chart_item
    llm, _ = mock_llm([json.dumps({"kind": "number", "expression": _bravo_value()})], tmp_path)
    r = ChartVerifier(llm=llm).verify(chart_item("What is the value of BRAVO?", OPTS),
                                      transform(bar_chart(), "none", 180), "B", [])
    assert r.ok and r.evidence["restore"] == "rotate 180", (r.reason, r.evidence.get("restore"))


# ---------------------------------------------------------------- counting verifier
def test_counting_on_an_underexposed_image():
    from tests.test_verifier_counting import dots
    opts = {"A": "8", "B": "12", "C": "16", "D": "20"}
    it = Item("counting_x", "", "Count the black beads in the image.", "", "counting", {"options": opts})
    dark = darken(dots(12), lo=1, hi=9)
    r = CountingVerifier(use_llm_spec=False).verify(it, dark, "B", [])
    assert r.ok and r.evidence["cv"]["restore"].startswith("levels"), r.reason
    assert outcome(CountingVerifier(use_llm_spec=False).verify(it, dark, "D", [])) == "reject"
