# tools/ — Görsel araçlar (Kişi C)

Her araç `common.types.Tool` alt sınıfıdır ve `tools/` altındaki bir modülde durur.
`agent/executor.py` ve `tools/registry.py` araçları otomatik bulur; yeni araç eklemek için
kayıt gerekmez. `_` ile başlayan modüller (`_cv.py`) ve `base.py`, `registry.py` taranmaz.

## Araç envanteri ve seçim gerekçesi

VTC-Bench'in referans araç zincirlerinde (`data/VTC-Bench_GTToolChain.tsv`) bizim üç
kategorimizde 23 farklı operasyon geçiyor. Kullanım sayıları (OCR 50, Counting 85, Chart 100 soru):

| VTC-Bench operasyonu | OCR | Counting | Chart | Toplam | Bizdeki araç |
|---|---:|---:|---:|---:|---|
| Convert Color | 48 | 84 | 89 | 221 | `convert_color` |
| Draw Contours | 3 | 69 | 77 | 149 | `find_contours` (annotate) |
| Binarize | 37 | 47 | 37 | 121 | `threshold` |
| Adjust Brightness | 41 | 29 | 32 | 102 | `enhance` (linear/gamma) |
| Morphology | 3 | 63 | 27 | 93 | `morphology` |
| Blur | 3 | 59 | 10 | 72 | `filter` (gaussian/median/bilateral) |
| Rotate | 15 | – | 47 | 62 | `rotate` |
| Measure Area | – | 6 | 51 | 57 | `find_contours`, `count_components` (alanlar) |
| Color Filter | – | 16 | 30 | 46 | `color_mask` |
| Crop | 26 | 1 | 16 | 43 | `crop` |
| Histogram Eq | 24 | 14 | 3 | 41 | `enhance` (equalize/clahe) |
| Sharpen | 21 | 3 | 14 | 38 | `filter` (sharpen) |
| Draw Line | – | 1 | 26 | 27 | `draw` |
| Flip | 9 | – | 15 | 24 | `rotate` (flip) |
| Watershed | – | 24 | – | 24 | `count_components` (split_touching) |
| Resize | 12 | – | 11 | 23 | `resize` |
| Edge Detect | – | 17 | 5 | 22 | `edge_detect` |
| Circle Detect | – | 7 | 8 | 15 | `detect_shapes` (circle) |
| Denoise | 4 | 4 | 3 | 11 | `filter` (nlmeans) |
| Draw Circle | – | 6 | 1 | 7 | `draw` |
| Line Detect | – | 4 | 3 | 7 | `detect_shapes` (line) |
| Approximate Polygon | – | 1 | 2 | 3 | `find_contours` (approx_epsilon) |
| Template Match | – | – | 1 | 1 | — (tek soru, alınmadı) |

Ek olarak VTC-Bench'te olmayan bir **`ocr`** aracı var. OCR ve Chart sorularında asıl
okuma işini o yapıyor, ve OCR/Chart verifier'ları da aynı motoru kullanıyor.

Seçim ilkeleri:
- Benzer operasyonlar tek araçta `method`/`mode` parametresiyle birleşti (Blur + Sharpen +
  Denoise → `filter`; Adjust Brightness + Histogram Eq → `enhance`; Rotate + Flip → `rotate`).
  Böylece planner'a giden araç listesi kısa kalıyor: 23 operasyonun 22'si **15 araçla** karşılanıyor.
- Sayma/ölçme araçları (`count_components`, `find_contours`, `detect_shapes`) sayıyı ve
  alanları `Observation.data`'ya, numaralı kutuları çizilmiş görseli `Observation.image`'a
  koyuyor. VLM neyin sayıldığını görüp parametreyi düzeltebilsin diye.

## Araçlar

| Araç | Ne yapar | Çıktı görseli |
|---|---|---|
| `crop` | Piksel kutusunu keser (sınır dışını sıkıştırır, `padding` ekleyebilir) | kesilmiş görsel |
| `resize` | `scale` ile büyütür/küçültür (küçük yazılar için zoom) | yeniden boyutlu |
| `rotate` | Açıyla döndürür ve/veya yatay/dikey çevirir (ayna yazı) | döndürülmüş |
| `convert_color` | gray, invert, HSV/LAB kanalları | tek kanal / ters |
| `enhance` | Parlaklık/kontrast (linear), gamma, histogram eşitleme, CLAHE | iyileştirilmiş |
| `filter` | gaussian, median, bilateral, nlmeans (gürültü), sharpen | filtrelenmiş |
| `threshold` | Otsu / sabit / adaptive ikili görsel | 0/255 maske |
| `color_mask` | İsimli renk (red, blue, ...) veya HSV aralığıyla maske | maske veya renkli kesit |
| `morphology` | open/close/erode/dilate/gradient/tophat/blackhat | işlenmiş |
| `edge_detect` | Canny kenarları | kenar maskesi |
| `count_components` | Bağlı bileşen sayımı, alan filtresi, isteğe bağlı watershed ayırma (`split_level` 0.6) | numaralı kutular |
| `find_contours` | Kontur sayısı, alan, çevre, dairesellik, köşe sayısı | çizilmiş konturlar |
| `detect_shapes` | Hough daire veya doğru tespiti | işaretlenmiş şekiller |
| `draw` | Çizgi, yatay/dikey kılavuz çizgi, dikdörtgen, daire, etiket | işaretlenmiş görsel |
| `ocr` | RapidOCR: satır metni, güven skoru, kutu (Çince + İngilizce) | yok (çalışma görseli değişmez) |
| `diagnose` | Ölçülmüş kalite raporu: karanlık / aşırı pozlama, kontrast, tuz-biber ve gren, bulanıklık, boyut, yön; her sorun için uygulanacak araç çağrısı (`tools/quality.py`) | yok (çalışma görseli değişmez) |
| `check_orientation` | Dik / 90-180-270 dönük / aynalı kararı: bulunan metin satırları 8 yönde yeniden tanınır ve oylanır; kanıt zayıfsa "uncertain" | yok (çalışma görseli değişmez) |
| `auto_fix` | `diagnose` sonucundaki güvenli düzeltmeleri sırayla uygular (gürültü noktaları, karanlık / düşük kontrast, parlama, güvenliyse yön); uygulanan adımları listeler | temizlenmiş görsel (sorun yoksa aynı görsel) |
| `read_chart` | Grafiği ÖLÇER (`tools/measure.py`, `verifiers/chart_extract.py` çıkarıcısının üstünde): tür, eksen kalibrasyonu (tick'ler, ızgaraya oturtma), her çubuk / işaretçi / pasta dilimi için renk, kategori ve değer ± ölçülmüş hata payı; basılı etiketlerle çapraz kontrol (sistematik kayma düzeltilir), ortak taban = 0 kontrolü, işaretçilerde doğrusal eğilim. Eğik / dönük görünüyorsa ya da ölçek kurulamazsa "NOT RELIABLE" der. `color` süzgeci ve isteğe bağlı bölge kutusu | yalnızca gösterim (ölçülen öğeler işaretli); çalışma görseli değişmez |
| `count_objects` | Sayımı güvenilirlik etiketiyle ÖLÇER: 4 bölütleme (3 eşik + uyarlamalı, ya da 3 renk maskesi, ya da verilen ikili maske) x 4 yöntem (bileşen, 2 seviyede watershed, toplam alan / tek nesne alanı); yalnızca aralık + `consistent` / `rough` / `unreliable` verir. `color`, `polarity`, bölge kutusu | yalnızca gösterim (ana maskenin konturları) |
| `zoom_text` | Metni TAM çözünürlükte bulur (1280 px kaba tarama + olasılık haritasındaki küçük yazı lekelerine en çok 4 adet 768 px karo), satırları bölgelere gruplar, her bölgenin OCR okuması / güveni / kutusu; isteğe bağlı arama kutusu, `query` (düz metin benzerliğiyle sıralama + eşleşen satırın devamı: etiket ve değer), `k`, `min_height`. Yön `quality`'nin satır oylamasıyla: genel ve bölge bazında, yalnız orta/yüksek güvende uygulanır ve yazılır; zayıf ipucunda ikinci görünüm `[n']` gösterilir. Yerel tuz-biber gürültüsü bloklarda medyanla temizlenir (`tools/textzoom.py`) | **yalnız gösterim**: en iyi k bölgenin numaralı montajı (≤1560 px, satırlar ~36 px harf), çalışma görseli değişmez |

## Sözleşme ve konvansiyonlar

- **Araçlar içeride hep pikselle çalışır**, aracın çalıştığı görsele göre (sol üst köşe 0,0). Kutular
  `x1, y1, x2, y2` (x2/y2 hariç).
- **Koordinat çerçevesi (v4, `tools/_frame.py`).** `agent.coord_frame: norm1000` iken planner koordinatları
  0–1000 göreli verir; executor araç çalışmadan önce piksele çevirir. Bunun için:
  - konum parametrelerine `params_schema`'da eksen işareti konur: `num(..., frame="x" | "y" | "len")`
    (`box_props()` bunu kendisi yapar); başka bir parametreye bağlı liste için
    `{"frame": {"by": "shape", "map": {"hline": "y", "vline": "x"}}}`;
  - çıktı verisindeki koordinatlar `output_frames` ile işaretlenir (`{"objects[].bbox": "box", "region": "box"}`;
    türler `x`, `y`, `len`, `box`, `pt`, `circle`); executor planner'a `data["view_norm1000"]` kopyasını gösterir,
    ham pikseller `data`'da kalır;
  - gözlem metninde koordinatları `fbox`, `fpt`, `fx`, `fy`, `flen` (+ `len_unit()`, `coord_note()`) ile yazın:
    geçerli çerçevede biçimlenir (doğrudan çağrılarda piksel);
  - planner'a farklı bir açıklama gerekiyorsa `description_norm1000`.
  Alan eşikleri (`min_area`, `max_area`) ve filtre çekirdek boyutları her iki çerçevede de pikseldir.
- Girdi BGR veya tek kanallı gri `uint8`. Araç girdiyi yerinde değiştirmez.
- `Observation.text`: tek satırlık İngilizce özet (planner okur).
  `Observation.data`: önce özet anahtarlar (`count`, `size`, ...), sonra listeler. Planner
  `data`'nın ilk ~600 karakterini görür; verifier'lar tamamını `Step.data` üzerinden okur.
- Sınır dışı parametreler sıkıştırılır ve bu `text`'te yazılır. Anlamsız girdi (boş kesit
  gibi) `ValueError` fırlatır; executor bunu `HATA: ...` gözlemine çevirir.
- İkili görsel bekleyen araçlar (`count_components`, `find_contours`) ikili olmayan girdiyi
  Otsu ile otomatik eşikler ve bunu `text`'te belirtir. Nesneler **beyaz** (ön plan) olmalı.
  Beyaz arka planda siyah nesneler içeren ikili/gri bir görsel (çoğunluk beyaz ve kenarlar beyaz)
  otomatik ters çevrilir ve bu da `text`'te yazılır.
- `detect_shapes shape=line` girdiyi yalnızca seyrek bir kenar haritasıysa (beyaz < %30) doğrudan
  kullanır; aksi halde önce Canny uygular.

## OCR motoru

Varsayılan motor [RapidOCR](https://github.com/RapidAI/RapidOCR) (PaddleOCR modelleri,
onnxruntime). Seçme nedeni:
- OCR sorularının bir kısmı Çince (`天`, `任璐` gibi cevaplar).
- `pip install` dışında sistem kurulumu gerektirmiyor, modeller paketin içinde.

Büyütme 12 MP / 8000 px ile sınırlıdır. Motor thread-safe değil, kilitle korunur; zaman aşımına
uğramış bir çağrı kilidi tutuyorsa sonraki çağrı 60 sn sonra hata verir (sonsuza dek beklemez).

`pytesseract` kuruluysa ve Tesseract sistemde varsa `engine="tesseract"` ile o da
kullanılabilir. Motor ilk kullanımda bir kez yüklenir (~1 sn). Büyük görselde (4032x3024) bir
okuma ~3.5 sn sürüyor.

Verifier'lar için doğrudan çağrı: `from tools.ocr import run_ocr, join_lines; lines = run_ocr(img)` →
`[{"text", "conf", "bbox": [x1,y1,x2,y2], "row"}, ...]` (okuma sırasına göre); `join_lines(lines)`
aynı satırı boşlukla, satırları `\n` ile birleştirir.

RapidOCR üzerine eklenen davranışlar:
- Motorun 0.5 altını sessizce atan filtresi kapalı. Filtreyi `min_conf` yapıyor (araçta varsayılan
  0.3). Düşük güvenli okumalar da planner'a/verifier'a ulaşıyor.
- Aynı metni parça parça iki kez bulan kutular (`2024` + `4`) ayıklanıyor: daha güvenli bir kutuyla
  %40'tan fazla örtüşen kutu atılıyor.
- Kısa kenarı 48 px'ten küçük görseller otomatik büyütülüyor. Küçük (≤160 px) görselde dedektör hiç
  kutu bulamazsa tüm görsel doğrudan tanıma modeline veriliyor (`rec_only: True`).

Bilinen zayıflıklar (verifier tasarımında dikkate alınacak):
- `ocr_7` plaka: tam görselde `MH02p.6980` okunuyor (gold `MH02DN6980`). Crop + büyütme de tam
  okumuyor.
- `ocr_49` (27x80 px, beyaz konturlu yazı): hiçbir ön işlemeyle okunamadı. VLM'e kalıyor.

## Test

```bash
pytest tests/test_tools.py tests/test_tools_registry.py -q
```
OCR testi motor kurulu değilse atlanır.
