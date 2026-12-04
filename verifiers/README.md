# verifiers/ — Verifier'lar (Kişi C: OCR, Chart; Kişi B: Counting)

Her verifier `common.types.Verifier` alt sınıfıdır. `verifiers/registry.py` kategoriye göre otomatik
bulur; loop (`agent/loop.py`) aday cevabı ilgili verifier'a gönderir.

## Sözleşme

`verify(item, image, candidate, trace) -> VerifyResult(ok, reason, evidence, suggested_answer)`.

- `item.answer` her zaman boştur: loop gold cevabı gizler.
- `trace`: ajanın o ana kadarki adımları (`Step.data` = araç çıktıları).
- Üç sonuç:
  - **onay** `ok=True`: loop durur (`stopped_by="verified"`).
  - **ret** `ok=False`: `reason` ve `suggested_answer` planner'a geri bildirim olarak gider.
  - **doğrulanamadı** `ok=False` + `evidence["unverifiable"]=True`: ret DEĞİLDİR; loop cevabı kabul
    eder (`stopped_by="unverifiable"`). Bunun için `verifiers.base.unverifiable(reason, **evidence)`.

Tasarım ilkesi: **verifier yalnızca somut bir karşı kanıt varsa reddeder.** OCR ve grafik okuma gürültülü.
Belirsiz durumda reddetmek doğru cevapları iterdi, bu yüzden belirsiz durumlar "doğrulanamadı" olur.

## Ortak yardımcılar (`verifiers/base.py`)

| Fonksiyon | Ne yapar |
|---|---|
| `normalize_answer` | B'nin `eval/normalize.py: normalize_answer` fonksiyonu varsa onu kullanır, yoksa yerel sürüm |
| `parse_number` | metindeki ilk sayı (`"1,234.5"`, `"12.8%"`, `"5 months"`) |
| `numbers_close` | sayıların toleranslı karşılaştırması |
| `text_similarity`, `edit_distance` | normalize edit-distance benzerliği |
| `option_text`, `closest_option`, `is_option_letter` | şık harfi ile metni arasında dönüşüm |
| `unverifiable` | "doğrulanamadı" sonucu üretir |
| `verifier_config`, `verifier_llm` | config'teki `verifiers` bölümü; verifier'ların ayrı LLM çağrıları (aynı log ve maliyet takibi) |

Diğer modüller:
- `locate.py`: LLM'den bölge isteme. Koordinat konvansiyonu deneyle seçildi: model görselin
  GÖRDÜĞÜ boyuttaki pikselini verir, ölçekleme kodda yapılır (`experiments/coord_frames/FINDINGS.md`).
- `safe_math.py`: `eval` yerine AST tabanlı aritmetik.

## OCR verifier (`ocr.py`)

Aday metin görselde bağımsız olarak okunabiliyor mu?

**Okumalar:** tüm görsel + ajanın kırptığı bölgeler (trace'teki crop/resize adımları orijinal
koordinata çevrilir). Ajanın flip/rotate adımları ve sorudaki "mirrored" ipucu uygulanır. Her bölge iki
ön işlemeyle okunur: (a) büyütme + adaptive threshold, (b) CLAHE. Bu okumalar adayı birebir bulamazsa
LLM'e **soruya göre** bölge sorulur (aday gösterilmez), o bölge kesilip aynı şekilde okunur.

**Karar:**

| Durum | Sonuç |
|---|---|
| Bir okuma adayı birebir içeriyor (adayın uzunluğu ≥ 2) | onay |
| En az iki güvenli okuma (OCR güveni ≥ 0.8) aynı farklı metni gösteriyor | ret + öneri |
| Yakın ama birebir olmayan okuma, tek karakterlik cevap, ya da hiçbir benzer metin yok | doğrulanamadı |

**Ön ölçüm** (50 OCR item'ı, trace yok, bölge adımı Haiku 5.5;
`experiments/verifier_check/ocr_gold_check.py`):

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold cevap | 5 | **0** | 45 |
| Bir karakteri bozulmuş cevap | **0** | 1 (gold'u önerdi) | 49 |

- Yanlış onay ve yanlış ret yok.
- Kapsam düşük (%10). VTC-Bench OCR görselleri bilerek zor (ayna, döndürülmüş, eğri, çok küçük yazı)
  ve OCR motoru bunların çoğunu okuyamıyor.
- Ara sürümlerden öğrenilen: "yakın eşleşmeyi gürültü say, onayla" kuralı yanlış onayların 4/5'ini
  üretiyordu. Bu kural kaldırıldı.
- Maliyet: doğrulama başına ~$0.0002 (Haiku), en fazla 1 LLM çağrısı.

**İsteğe bağlı LLM okuyucu** (`verifiers.ocr.llm_read`, varsayılan kapalı): yukarıdaki okumalar sonuç
vermezse LLM bulunan bölgeyi iki farklı kırpımda okur (sıkı; %50 geniş + CLAHE). İki okuma aynı değilse
doğrulanamadı; aynıysa adayla eşleşme onay, farklılık ret + öneri. Aynı 50 item'da: gold 9 onay /
**5 ret**, bozuk 0 onay / 11 ret. Kapsam artıyor ama yanlış ret de geliyor ve ajanın VLM'inden
bağımsız değil; bu yüzden varsayılan kapalı, ablation kolu olarak ölçülür
(`experiments/verifier_check/RESULTS.md`).

## Chart verifier (`chart.py`, `chart_extract.py`)

Grafikten değerleri bağımsız oku, soruyu yeniden hesapla. İki katmanlı ve ikisi de ajanın VLM'inden
bağımsız:

1. **Algı (yalnızca OpenCV + OCR):**
   - eksenler: hizalı sayısal tick etiketleri, doğrusal uydurma R² ≥ 0.995; OCR'ın bozduğu tek bir
     etiket atılır; yapışık/gürültülü etiketler bölünür, okunamayan şerit 2x yeniden okunur
   - tarih eksenleri (YYYY.M, YYYY-MM, ay adları, tam tarih): değerler ilk tick'ten itibaren ay/gün
   - çubuklar: alt/üst değer; yığılmış, şelale ve tarih eksenli Gantt (başlangıç, bitiş, süre) dahil
   - çizgi grafiği noktaları; işaretçisiz çizgiler kategori konumlarında renkle izlenir
   - pasta/halka dilimlerinin alan payı ve renk adları
   - basılı veri etiketleri ve kategori etiketleri
2. **Hesap:** metin tabanlı LLM çağrısı. Görseli de ajanın cevabını da görmez; olgulardan aritmetik
   ifade yazar. İfade `safe_math` ile hesaplanır. İfadedeki her sayı olgularda geçmeli (%1 pay); model
   dünya bilgisinden sayı ekleyemez.

**Karar** (tolerans `verifiers.chart.rel_tol`, varsayılan %5; yüzde/oran birimi otomatik eşlenir):

| Hesaplanan değerin tolerans bandında | Sonuç |
|---|---|
| Yalnızca ajanın şıkkı | onay |
| Ajanın şıkkı yok, başka şık(lar) var | ret + en yakın şık önerisi |
| Birden çok şık (şıklar okuma hassasiyetinden yakın) | doğrulanamadı |
| Hiçbir şık; ya da olgular yetersiz / desteklenmeyen grafik | doğrulanamadı |

- **Pasta payları:** alan ölçümünün hatası mutlak ~1 yüzde puanı (`pie_abs_pp`). İfadede kullanılan her pay
  için bant `pie_abs_pp / pay` kadar genişler; küçük dilimlerde bu %5'ten büyüktür. Bu kural chart_5'teki
  yanlış reddi giderdi (gerçek %8, ölçülen %7.2).
- **Sayım soruları** ("how many", "count", "number of") ve makul bir öğe sayısı: yalnızca birebir eşleşme
  onaylar, uyuşmazlık doğrulanamadı olur (CV sayımı üst üste binen öğeleri kaçırabilir).

- **Desteklenen:** dikey/yatay çubuk (yığılmış, şelale, Gantt), çizgi (işaretçili ya da düz), pasta/halka,
  basılı veri etiketi olan her grafik.
- **Desteklenmeyen** (doğrulanamadı döner): 3B, logaritmik eksen, harita, radar, dağılım, ısı haritası.

**Ön ölçüm** (100 chart item'ı, hesap LLM'i Haiku 5.5; `experiments/verifier_check/RESULTS.md`):

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold şık | 5 | **0** | 95 |
| En yakın yanlış şık | **0** | 6 | 94 |

- Retlerin 4'ünde gold şık önerildi; gold olmayan şık hiç önerilmedi.
- Olgu çıkarılabilen grafik: 86/100 (ilk sürümde 57). Doğrulanamayanların çoğunda (66) olgular sorunun
  gerektirdiği değeri içermiyor.

## Config (`config.yaml` → `verifiers`)

```yaml
verifiers:
  llm_model: null        # verifier LLM çağrıları için model; null = llm.model
  ocr:
    llm_region: true     # ucuz okumalar yetmezse LLM'den bölge iste
    confident: 0.8       # ret için gereken OCR güveni (Hafta 5'te dev kümesinde ayarlanacak)
    llm_read: false      # ablation: LLM bölgeyi iki kırpımda okur (kapsam artar, yanlış ret de gelir)
  chart:
    rel_tol: 0.05
    pie_abs_pp: 1.0      # pasta payı ölçüm hatası (yüzde puanı)
```

## Test

```bash
pytest tests/test_verifier_ocr.py tests/test_verifier_chart.py tests/test_safe_math.py tests/test_verifier_base.py -q
```

Testler API çağırmaz (LLM adımları mock).

## Açık işler

- **Hafta 5 ölçümü:** B'nin dev bölmesinde gerçek ajan trace'leriyle doğru onay / yanlış onay /
  doğru ret / yanlış ret oranları. `confident` ve `rel_tol` buna göre ayarlanacak.
- **Chart kapsamı:** sonraki darboğaz algı değil, olguların soruya yetmemesi (seri/lejant eşleştirme,
  alt grafikler).
- **OCR LLM okuyucu:** ablation'da ayrı kol; yanlış ret oranı dev kümesinde yeniden ölçülmeli.
