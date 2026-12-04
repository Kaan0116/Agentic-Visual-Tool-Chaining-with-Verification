# Bulgular: koordinat çerçevesi deneyi (Haiku 5.5 ve Opus 5.5, 2026-12-04)

Koşu: `python -m experiments.coord_frames.run --model claude-haiku-5-5 --n-small 20 --run-id haiku_v1`.
94 hedef × 4 kol = 376 çağrı, maliyet **$0.12**, hata 0. Hedefler: 22 büyük görselde (>1568 px) 74 metin
satırı, 20 küçük görselde 20 satır (kontrol grubu). Kollar ve ölçütler için `README.md`'ye bakın.

## Sonuçlar

| Kol | Büyük görsel: kullanılabilir kırpma | Medyan IoU | Medyan merkez hatası (% köşegen) | Kırpımda OCR başarısı* | Küçük görsel (kontrol): kullanılabilir kırpma |
|---|---:|---:|---:|---:|---:|
| A: bugünkü (orijinal piksel, model ölçekler) | 26/74 (%35) | 0.71 | 0.26 | 46/56 (%82) | 9/20 (%45) |
| B: 0–1000 normalize | 25/74 (%34) | 0.63 | 0.55 | 41/56 (%73) | 4/20 (%20) |
| **C: görülen görselin pikseli, kod ölçekler** | **40/74 (%54)** | **0.80** | **0.10** | 45/56 (%80) | 8/20 (%40) |
| D: 2576 px sınırı, orijinal piksel | 32/74 (%43) | 0.77 | 0.09 | 47/56 (%84) | 9/20 (%45) |

\* Yalnızca gold kutusu OCR ile okunabilen hedeflerde (56/74).

Eşleştirilmiş karşılaştırma (aynı hedefte biri başarılı, diğeri başarısız), büyük görseller:

| Karşılaştırma | İlki kazandı | İkincisi kazandı |
|---|---:|---:|
| C - A | 14 | 0 |
| C - D | 10 | 2 |
| D - A | 8 | 2 |
| C - B | 18 | 3 |

Görsel başına ortalama kullanılabilir kırpma (22 büyük görsel): A 0.34, B 0.31, **C 0.51**, D 0.41.

Görsel boyutu kontrolü: girdi token sayıları gönderilen boyutla tutarlı (ör. D kolunda 2336x1252 →
3960 token, beklenen ~3900). Haiku 5.5 de 2576 px'e kadar görselleri ek küçültme yapmadan alıyor.

## Yorum

1. **C en iyi:** model gördüğü görselin pikselinde kutu verip ölçeklemeyi kod yaptığında yer gösterme
   belirgin şekilde daha iyi. A'ya karşı 14–0, D'ye karşı 10–2.
2. **Normalize koordinat (B) Claude için en kötü**, özellikle küçük görsellerde (%20).
3. **D (daha büyük görsel), A'dan iyi ama C'den kötü.** Daha çok piksel göndermek tek başına yetmiyor;
   modelin kendi gördüğü çerçevede konuşması daha önemli.
4. **Pratik etki, OCR'lı kırpmada daha küçük:** kenar payı eklenince A, C ve D'de OCR başarısı %80–84.
   Fark esas olarak sıkı kutularda (crop → zoom) ortaya çıkıyor. Hangi kol seçilirse seçilsin kırpmaya
   kenar payı eklemek gerekli.

## Opus 5.5 ile doğrulama

`python -m experiments.coord_frames.run --n-small 20 --run-id opus_v1` (config modeli `claude-opus-5-5`,
effort low). 376 çağrı, maliyet **$3.90**, hata 0. Ham sonuçlar: `results_opus_v1.jsonl`.

| Kol | Büyük görsel: kullanılabilir kırpma | Medyan IoU | Medyan merkez hatası | Küçük görsel (kontrol) |
|---|---:|---:|---:|---:|
| A: bugünkü | 44/74 (%59) | 0.81 | 0.11 | 7/20 (%35) |
| B: 0–1000 normalize | 46/74 (%62) | 0.79 | 0.11 | 4/20 (%20) |
| **C: görülen görselin pikseli** | **49/74 (%66)** | **0.84** | **0.07** | 9/20 (%45) |
| D: 2576 px sınırı | 44/74 (%59) | 0.81 | 0.07 | 7/20 (%35) |

Eşleştirilmiş (büyük görseller): C–A 7–2, C–D 9–4, C–B 7–4. Görsel başına ortalama: A 0.59, B 0.65,
**C 0.66**, D 0.58.

**Sonuç:** C iki modelde de en iyi, ama Opus'ta fark küçük. Opus ölçeklemeyi kendi başına Haiku'dan çok
daha iyi yapıyor. Bugünkü A'ya göre +7 puan; 7–2'lik eşleştirilmiş fark bu örneklem büyüklüğünde
istatistiksel olarak ikna edici değil. B (normalize) küçük görsellerde iki modelde de en kötü.

## D kolu hakkında not (gözden geçirmede bulundu)

D kolunun istemi görselin ORİJİNAL boyutunu söyler. Görsel 2576 px / 3.75 MP sınırını aşıyorsa gönderilen
görsel yine küçülür; bu durumda D, "daha büyük görselle A" olur, "1:1 piksel" değil. 22 büyük görselin
8'i sınırı aşıyor (chart_81, chart_82, ocr_10, ocr_11, ocr_13, ocr_14, ocr_15, ocr_28).

| Alt küme (büyük görseller) | Model | A | B | C | D |
|---|---|---:|---:|---:|---:|
| D sınırı içinde (46 hedef) | Haiku | 15 | 17 | **25** | 23 |
| D sınırını aşan (28 hedef) | Haiku | 11 | 8 | **15** | 9 |
| D sınırı içinde (46 hedef) | Opus | 30 | 29 | **32** | 30 |
| D sınırını aşan (28 hedef) | Opus | 14 | 17 | **17** | 14 |

- C her iki alt kümede de en iyi ya da eşit en iyi; ana sonuç değişmiyor.
- "D, C'den kötü" karşılaştırması kısmen bu karışıklıktan geliyor: sınır içindeki görsellerde Haiku'da
  D (23) C'ye (25) çok yakın. Yani 1:1 piksel gönderebildiğimiz sürece D de iyi; sorun sınırı aşan
  görsellerde.

## Sınırlar

- İki model, her biri tek koşu (tekrar yok).
- 74 büyük hedef 22 görselden geliyor; aynı görseldeki hedefler bağımsız değil. Eşleştirilmiş
  sayımlar yönü güvenilir gösteriyor ama p-değerleri iyimser olur.
- Görev "verilen metni bul". Planner'ın asıl kullanımında (cevabı bilmeden bölge seçme) mutlak oranlar
  farklı olacaktır; kollar arası sıralamanın korunması beklenir.

## Öneri

- **Verifier'lar (Kişi C):** LLM'den bölge isteyen her verifier C konvansiyonunu kullanır: görseli
  bilinen boyuta küçült, o boyutta piksel iste, kodla ölçekle. Bu `verifiers/ocr.py`'ye uygulandı.
- **Planner (Kişi A):** planner Opus'ta kalacaksa C'ye geçmek isteğe bağlı ve düşük öncelikli (+7 puan,
  zayıf kanıt). Planner Haiku'ya geçerse önemli (+19 puan). Geçiş yapılırsa: planner'a gösterilen
  boyut = gönderilen boyut; executor koordinat parametrelerini ölçekler; araç çıktılarındaki kutular
  aynı oranla geri ölçeklenir.
