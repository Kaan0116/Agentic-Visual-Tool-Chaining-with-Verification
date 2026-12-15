# v5 sonuçları (dev ve test): değişiklikleri ve gerekçeleri

> **Nihai test sonucu** (164 soru, bir kez değerlendirildi): VTC-Bench yöntemiyle (LLM judge) ajan
> **%61.9**, baseline **%48.8**, fark **+13.1 puan**. Yalnız katı eşleşmeyle: %59.5 / %47.3, +12.2 puan.
> Ayrıntı: [Nihai test değerlendirmesi](#nihai-test-değerlendirmesi). Aşağıdaki dev sayıları ayar yapılan bölmedendir.

Dev bölmesi: 71 soru (OCR 15, Counting 26, Chart 30). Model: `configs/claude_small.yaml` içindeki `llm.model` (planner, baseline, taslak,
verifier'ların LLM çağrıları), h0–h2 `effort: low`, h3'ten itibaren `medium`, `--config configs/claude_small.yaml` (`configs/claude.yaml` üzerine kurulu).
Doğruluk katı kuralla (`eval/normalize.py: answers_match`); nihai dev ve test sonuçları ayrıca LLM judge ile puanlandı.

**Gürültü:** Claude `temperature`/`seed` kabul etmiyor. Aynı ayarla iki önbelleksiz baseline koşusu 71 sorunun
19'unda farklı cevap verdi, 7'sinde doğruluk değişti (%47.9 / %52.1). Bu yüzden her kol iki kez koşuldu
(`--cache-salt r2`: ayrı ama kalıcı önbellek) ve ortalama raporlanıyor; tek koşuda ±4 puanlık fark gürültüdür.

```bash
H="--config configs/claude_small.yaml --split dev"
python -m baseline.run_baseline $H --run-id h2_dev_baseline --workers 8
python -m baseline.run_baseline $H --run-id h2_dev_baseline_r2 --cache-salt r2 --workers 8
python -m agent.run $H --run-id h2_dev_agent --workers 6
python -m agent.run $H --run-id h2_dev_agent_r2 --cache-salt r2 --workers 6
python -m eval.run_eval runs/h2_dev_agent --compare runs/h2_dev_baseline --judge --judge-provider anthropic --judge-model claude-sonnet-5-5
```

Bir ajan koşusu (71 soru) ~$0.30 ve 6 paralel işle ~8 dk; baseline ~$0.02.

## Sonuçlar (doğru / 71)

| sürüm | baseline (koşu 1 / 2) | ajan (koşu 1 / 2) | ajan ort. | ajan − baseline (ort.) |
|---|---|---|---|---|
| h0: v4 kodu, `claude.yaml` (pixel, strict kapı, v3 promptu) | 37 / 34 | 36 / – | %50.7 | −0.7 pp |
| h1: + bozulma teşhisi promptu, taslağa bağlanmama, `free` kapı | 39 / 36 | 42 / 41 | %58.5 | +5.6 pp |
| h2: + `seen` çerçeve, cevap biçimi (özgün yazı, basılı birim) | 36 / 42 | 44 / 43 | %61.3 | +6.4 pp |
| h3: + `effort: medium` (baseline, taslak, planner, verifier'lar) | 36 / 41 | 45 / 46 | %64.1 | +9.9 pp |
| h4: + "baş aşağı fotoğraf / aşırı pozlama" ipuçları (geri alındı) | (h3) | 45 / 42 | %61.3 | — |
| h6: denetim düzeltmesi (promptta dev etiketi yok) + analiz ek açıklaması yalnız gösterim | 36 / 36 | 41 / 46 | **%61.3** | **+10.6 pp** |
| h6 kontrol kolu: ek açıklama çalışma görseli olur (eski davranış) | 36 / 36 | 40 / 44 | %59.2 | +8.5 pp |

| h7 ablation: verifier'sız (`--no-verifier`) | 36 / 36 | 47 / 44 | %64.1 | +13.4 pp |
| h13: + `read_chart` / `count_objects` (+ istem, `max_obs_chars: 1400`) | 36 / 36 | 46 / 44 | %63.4 | +12.7 pp |
| h13: + `zoom_text` (+ istem) | 36 / 36 | 50 / 46 | %67.6 | +16.9 pp (araca bağlanamaz, bkz. 17) |
| h7: `draft_samples: 3` (çoğunluk oylu taslak) | 36 / 36 | 44 / 44 | %62.0 | +11.3 pp |
| h8: `--second-look` (aynı VLM'le cevabı görmeden 2 okuma) | 36 / 36 | 40 / 44 | %59.2 | +8.5 pp |
| h9: + `diagnose` / `check_orientation` / `auto_fix` araçları (planner isterse çağırır) | 36 / 36 | 48 / 46 | %66.2 | +15.5 pp |
| h9: + `auto_diagnose` (teşhis döngüden önce otomatik) | 36 / 36 | 47 / 48 | **%66.9** | **+16.2 pp** |
| h10: h9 + `--min-tool-calls 0` (ilk araç zorunlu değil) | 36 / 36 | 47 / 47 | %66.2 | +15.5 pp |
| h12: h9 kodu, donmuş kopyadan tekrar (eski verifier'lar) | 36 / 36 | 46 / 47 | %65.5 | +14.8 pp |
| h12: + yeni verifier'lar (`verifiers/restore.py`) — **güncel varsayılan** | 36 / 36 | 47 / 48 | %66.9 | +16.2 pp |
| h12: + `draft_samples: 3` | 36 / 36 | 45 / 44 | %62.7 | +12.0 pp |
| h12: + `draft_samples: 3` + `effort_routing: on` | 36 / 36 | 47 / 44 | %64.1 | +13.4 pp |

h0–h5'in mutlak sayıları **iyimser**: h2–h5 promptundaki biçim örneği ("苏州, Suzhou değil") bir dev sorusunun
(ocr_27) altın cevabıydı. h6'da veri setinde geçmeyen bir örnekle değiştirildi; h6 temiz karşılaştırmadır.

h2 kategori bazında (koşu 1 / koşu 2, baseline → ajan): OCR %33→%40 / %33→%40, Counting %58→%65 / %65→%58,
Chart %53→%70 / %67→%73.

## Bulgular ve değişiklikler

1. **Strict kapı zararlı.** h0'da kapı 15 cevabı geri aldı: 8'inde planner doğru / taslak yanlış, 3'ünde
   tersi (net −5 soru). Verifier 71 sorunun 50'sinde "doğrulanamadı" diyor; kapı fiilen "taslağı koru" demek.
   Örnek: chart_46'da planner ayna grafiği çevirip doğru cevabı (A) buldu, kapı yanlış taslağa (C) döndü.
   → `configs/claude.yaml: change_policy: free`.
2. **Görseller kasıtlı bozulmuş.** VTC-Bench görselleri döndürülmüş (chart_18, chart_41), aynalanmış (ocr_5 plakası,
   chart_46), tuz-biber gürültülü (ocr_12, ocr_20), karanlık (counting_12). Taslak bu bozulmalara takılıyor;
   eski prompt planner'a "taslağı açık kanıt olmadıkça koru" diyordu, planner göstermelik bir crop yapıp taslağı
   tekrarlıyordu. → Sistem promptuna bozulma kontrol listesi (döndürme → rotate, ayna → flip, gürültü → median,
   karanlık → gamma/clahe, küçük → crop+resize; temizlenmiş görselden oku), taslak "tek hızlı bakış, temiz
   görselde yeniden türet" diye çerçevelendi. Ör. ocr_20: median filtre sonrası 93,000 → 63,000.
3. **Cevap biçimi.** ocr_27'de planner düşüncesinde 苏州 yazıp cevaba "Suzhou" yazdı; ocr_24'te basılı "1573 kJ"yi
   kcal'e çevirdi. → Planner ve baseline promptlarına: metni özgün yazısıyla, değeri basılı birimiyle ver
   (çevirme, dönüştürme yok). Baseline da aynı kuralı görür (taslak = baseline çağrısı).
4. **Koordinat çerçevesi.** Model 1568 px'e küçültülmüş görseli görüp orijinal pikselde kutu vermek zorundaydı;
   ocr_10'da (3840x2880) planner "önceki kırpmam ekran koordinatıydı" deyip ikinci kez kırptı. Koordinat deneyinde
   Claude için en iyi kol C idi (gördüğü görselin pikseli, kod ölçekler; `experiments/coord_frames/FINDINGS.md`).
   → Yeni çerçeve `agent.coord_frame: seen` (`tools/_frame.py`): planner gördüğü boyutları görür, executor
   ölçekler. Küçültülmeyen görsellerde `pixel` ile aynı. Dev'de 71 görselin 17'si 1568 px'ten büyük.

5. **Effort.** `medium` baseline'ı değiştirmedi (%54.9 → %54.2, gürültü içinde) ama ajanı +2.8 puan artırdı:
   ek düşünme araç çıktısı üzerinde akıl yürütürken (ölçek okuma, büyüme oranı hesabı) işe yarıyor.
   Maliyet ajan koşusu başına $0.30 → $0.34. → `configs/claude_small.yaml: effort: medium`.

6. **Analiz araçlarının ek açıklaması.** count_components / find_contours / detect_shapes numaralı kutulu renkli
   görseli çalışma görseli yapıyordu; planner ikinci kez saydığında araç bu çizimi Otsu'yla yeniden eşikleyip
   anlamsız sayı veriyordu (counting_37: maskede 21 blob, çizimde 1-2). Artık ek açıklama yalnızca gösterilir
   (`agent.annotations_display_only`, varsayılan açık); araçlar önceki maskede kalır. Aynı kodla eşleştirilmiş
   kollar (h6): %61.3 / %59.2. count_components artık toplam beyaz alanı yazar ve birleşik bloblar için
   "toplam alan / tek nesne alanı" tahminini önerir (counting_37'de 65879 / 234 ≈ 281, gold 287; planner bu
   koşularda ipucunu "kaba" bulup kullanmadı).
7. **Altyapı.** Paralel koşuda OCR motoru tek kilitte kuyruğa giriyordu ("OCR engine busy", h4'te 12 kez):
   motor havuzu + motor başına 2 onnxruntime iş parçacığı (boşta 4-10x hızlı).

8. **Verifier'ın katkısı (h7 ablation): sıfır.** Verifier'sız kol %64.1, tam sistem %61.3; ama iki kol arasında
   farklı çıkan 34 item'ın **hepsinde** verifier hem taslağa hem cevaba "doğrulanamadı" demişti: hiçbir kararı
   değiştirmedi. Fark, planner geçmişindeki "verifier: NOT CHECKED" satırının istemi değiştirmesinden doğan
   örnekleme gürültüsü. Verifier cevapların ~%7'sini kontrol edebiliyor (chart onayları 8/8 doğru,
   counting retleri ~%50 isabetli). Hipotezin "verifier katkısı" kısmı için asıl iş verifier kapsamı.
9. **Çok örnekli taslak (h7):** 3 bağımsız bakışın çoğunluğu taslak doğruluğunu 36 → 37-38/71 yaptı, ajan %62.0
   (tek taslak %61.3), maliyet +%16. Gürültü içinde; varsayılan kapalı (`agent.draft_samples: 1`). Oylar 71 sorunun
   25-28'inde ayrışıyor: belirsizlik sinyali olarak ileride kullanılabilir.

10. **Second look (h8):** kapsam büyüyor (koşu başına ~5 yerine 23-29 onay) ve onaylar %77 doğru (40/52),
    "doğrulanamadı" kalanlar %41 doğru: iyi bir güven sinyali. Ama doğruluk artmıyor (%59.2): onay hiçbir şeyi
    düzeltmiyor, 12 yanlış onay araçlar devreye girmeden döngüyü bitiriyor (OCR onayları 5/10). Varsayılan kapalı.
11. **Görsel kalite araçları (h9, `tools/quality.py`).** `diagnose` karanlık/parlama/kontrast/gürültü/bulanıklığı
    ve görseldeki metinden dönme/aynalamayı ÖLÇER, her sorun için hazır araç çağrısı verir; `auto_fix` güvenli
    düzeltmeleri uygular. Yön kararı satır bazında yeniden tanıma farkına dayanır ve emin değilse "uncertain" der:
    71 dev görseli + 672 yeniden yönlendirilmiş varyantta 0 yanlış iddia; yanlış yönlü 26 dev görselinin 18'i
    bulundu (ocr_5, ocr_26 gibi okunamayan metinlerde "uncertain"). Eşikler dev'de ayarlandı, ayrı doğrulama yok.
    `agent.auto_diagnose` teşhisi planner'ın ilk isteminin önüne koyar (LLM çağrısı yok): %66.9. Yalnızca araç
    olarak sunulduğunda planner 71 sorunun 2-3'ünde çağırdı (%66.2): o koldaki artışın çoğu araçlara
    bağlanamaz (gürültü ±3 puan, istem metni değişti).

12. **İlk araç zorunluluğu (h10):** kaldırınca doğruluk aynı (%66.2), LLM çağrısı %13 az; ama 71 cevabın 24-29'u hiç
    araç kullanmıyor (zorunluyken 5). Proje planı araçlı döngü istediği için zorunluluk kalır.
13. **Yeni verifier'lar (h12):** verifier görselin kendi kopyasında bozulmayı (karanlık, gürültü, dönme, ayna) geri alıp
    öyle kontrol eder; iz tutarlılığı artık ret vermez. Canlı kararlar, iki koşu toplamı: eskide 7 doğru / 6 yanlış,
    yenide 14 doğru / 1 yanlış. Kapsam hâlâ düşük (kayıtlı 556 adayda %4.3 -> %6.7). Doğruluk farkı (+2 soru, iki koşuda)
    gürültü içinde: kazanç kararların isabetinde.
14. **Oylama ve emek yönlendirme (h12): doğruluk artmadı**, maliyet %10 / %24 arttı; varsayılan kapalı. Güven etiketi ise
    ayırt edici (yönlendirme kolu, iki koşu): high 38/41 (%93), medium 15/29 (%52), low 38/72 (%53). Pratikte "bu cevaba
    güven / elle kontrol et" işareti olarak kullanılabilir.
15. **Ölçüm notları.** h11 kolları GEÇERSİZ sayıldı: `tools_by_category: null` olduğu için planner o sırada yazılmakta olan
    araç modüllerini gördü. h9 koşuları sırasında verifier kodu değişiyordu; h12 bu yüzden donmuş kopyalardan koşuldu.
    h12 kolları ortak LLM önbelleğini paylaşır: aynı istemler h9 ile aynı cevabı verir, yani h12 bağımsız yeni bir
    örneklem değildir. Tüm ayarlar aynı 71 dev sorusunda seçildi (test sonucu: aşağıda).

16. **Ölçüm araçları (h13): kazanç yok.** `read_chart` iki koşuda 25 soruda kullanıldı: 16 doğru, aynı sorular araçsız
    18 doğru. `count_objects` 16 soruda: 11 doğru, araçsız 10. `count_objects` 26 dev sayım görselinin 24'ünde kendini
    "UNRELIABLE" ilan ediyor (kalabalık, hayvan, yığın). `read_chart` çok panelli grafiklerde yanıltıcı olabiliyor
    (chart_67, chart_70) ve grafik verifier'ıyla aynı çıkarıcıyı kullandığı için onayı bağımsız olmaktan çıkarıyor.
17. **`zoom_text` (h13): toplam %67.6 ama araçtan değil.** Araç 19 soruda kullanıldı: 7 doğru, aynı sorular araçsız 8
    doğru; artış aracın çağrılmadığı sorulardan (istem değişince oynayan cevaplar). Metni büyütüp okunur kılıyor, ama
    OCR hatalarının çoğu bulanık/silik metin ya da katı biçim eşleşmesi.
    Üç araç da kodda durur, varsayılan listede yoktur; `agent.tools_by_category`'ye eklenerek açılır.

18. **Otomatik teşhis yük altında atlanabiliyordu.** Altı koşuda (h9 auto_diagnose, h12 eski/yeni verifier; ikişer tekrar) 71
    sorunun 2-4'ünde teşhis adımı yok; makine yüklüyken 20 sn araç sınırıyla uyumlu, ama o sırada kaydedilmiyordu.
    Artık uyarı loglanır ve `meta.auto_diagnose_error`'a yazılır. Teşhisin hiç atlanmadığı son koşu (h14, güncel
    varsayılan): 47 / 48, aynı doğruluk.

## Nihai test değerlendirmesi

Commit `d664fb1`, `configs/claude_small.yaml`, 164 test sorusu (dev ile kesişim yok). Kurallar sonuçtan önce sabitlendi: iki tekrar,
ikisinin ortalaması, katı eşleşme, sonuca göre ayar ya da yeniden koşu yok. API hatası ve atlanan teşhis: 0.

| kategori | n | baseline (1. / 2.) | ajan (1. / 2.) | baseline ort. | ajan ort. | fark [%95 CI] |
|---|---|---|---|---|---|---|
| ocr | 35 | 8 / 6 | 13 / 13 | %20.0 | %37.1 | +17.1 [+7.1, +28.6] |
| counting | 59 | 27 / 33 | 36 / 37 | %50.8 | %61.9 | +11.0 [+2.5, +19.5] |
| chart | 70 | 42 / 39 | 46 / 50 | %57.9 | %68.6 | +10.7 [+2.9, +18.6] |
| **hepsi** | 164 | 77 / 78 | 95 / 100 | **%47.3** | **%59.5** | **+12.2 [+7.3, +17.4]** |

CI: soru bazında eşli bootstrap (iki tekrarın farkının ortalaması). McNemar, tekrar başına: p=0.002 ve p<0.001.
Maliyet: ajan soru başına ~$0.0050, baseline ~$0.0003 (yaklaşık 15 kat).

**VTC-Bench yöntemiyle (LLM judge) — ana sonuç.** Aynı kayıtlı cevaplar; ajan ve baseline yeniden koşulmadı. Önce katı
kural, kural "yanlış" derse judge (yalnız yanlıştan doğruya çevirebilir). Judge: `claude-sonnet-5-5` (`eval.judge.model`),
değerlendirilen modelden farklı. Judge, katı sonuç görüldükten sonra eklendi.

| kategori | n | baseline (1. / 2.) | ajan (1. / 2.) | baseline ort. | ajan ort. | fark [%95 CI] |
|---|---|---|---|---|---|---|
| ocr | 35 | 11 / 8 | 17 / 17 | %27.1 | %48.6 | +21.4 [+10.0, +34.3] |
| counting | 59 | 27 / 33 | 36 / 37 | %50.8 | %61.9 | +11.0 [+2.5, +19.5] |
| chart | 70 | 42 / 39 | 46 / 50 | %57.9 | %68.6 | +10.7 [+2.9, +18.6] |
| **hepsi** | 164 | 80 / 80 | 99 / 104 | **%48.8** | **%61.9** | **+13.1 [+7.9, +18.3]** |

Judge 104 cevaba baktı, 13'ünü doğru saydı (hepsi OCR, 4 soru): "WC-29-56" = "WC2956" gibi. Tartışmalı olan "Hunan" =
"湖南"; ajan ve baseline'da iki tekrarda aynı, farkı etkilemez. Judge seçimi mutlak sayıyı 1-2 puan oynatır, farkı değiştirmez:
`claude-opus-5-5` ile %63.1 / %50.0, değerlendirilen modelin kendisiyle %62.5 / %49.4; fark üçünde de +13.1.
Dev, aynı judge: ajan 48 / 49 (%68.3), baseline 36 / 36 (%50.7), +17.6 puan.

Aşağıdaki maddeler katı eşleşme sayılarıyladır.

- **Dev'den düşük:** ajan %66.9 -> %59.5, fark +16.2 -> +12.2 puan. Ayarlar dev'de seçildiği için beklenen yönde;
  baseline da testte daha düşük (%50.7 -> %47.3).
- **Verifier kazancın kaynağı değil:** koşu başına cevapların yalnız 7-9'u `verified` ile bitti. 20 kararın 15'i doğru;
  5 yanlışın hepsi katı eşleşmede yanlış sayılan OCR onayı. Dev'deki 14/1 isabet testte tutmadı.
- **Güven etiketi:** varsayılan ayarda (tek taslak) `high` yalnız 12 cevapta çıktı, 9'u doğru. Dev'deki 38/41, oylama +
  yönlendirme açıkken ölçüldü ve testte denenmedi; dev dışında doğrulanmış sayılmaz.
- Test bölmesi artık görüldü: bundan sonra ona bakarak ayar yapılırsa bu sayı tarafsız olmaktan çıkar.

## Gereksinim denetimi (proje planı + VTC-Bench)

| Şart | Durum |
|---|---|
| Gold cevap planner/verifier'a gitmez | ✓ (`answer=""`) |
| Referans araç zinciri yalnız tanı için (VTC-Bench README) | ✓ planner görmüyordu; verifier'a giden `meta`'dan da çıkarıldı (test) |
| Test bölmesine dokunulmaz; ayar dev'de | ✓ tüm ayarlar dev'de; test, ayarlar dondurulduktan sonra bir kez değerlendirildi |
| Baseline: aynı soru, model, sarmalayıcı, effort, cevap kuralı | ✓ taslak = baseline çağrısı |
| Promptta dev etiketi yok | ✓ h6'dan itibaren (yukarıya bakın) |
| temperature 0 / seed | Claude kabul etmiyor; önbellek + 2 tekrar ortalaması |
| "En az iki adımlı döngü" | Verifier taslağı onaylarsa araçsız durulur (~%6). `verify_draft_stop: false` her cevapta en az bir araç ister |
| Verifier katkısı ablation ile | ✓ h7: ölçülebilir katkı yok (madde 8) |
| VTC-Bench puanlaması LLM judge (varsayılan gpt-4o-mini) | ✓ Ana sonuç judge'lı (önce kural, yanlışsa judge). Judge gpt-4o-mini değil `eval.judge.model`; promptlar bizim |

## Açık kalanlar

- **Counting:** planner'ın taslağı değiştirdiği sayım sorularında 4 koşu toplamı 15 düzelme / 13 bozulma; klasik
  CV sayımları (kuşlar: aynı görselde 163–194) seçenek aralığından (~%7) daha gürültülü.
- **OCR:** kalan hatalar çoğunlukla okunamayan metin (ocr_12 gürültülü rakam, ocr_13 el yazısı Çince) ya da
  kuralın kabul etmediği biçim (ocr_20 "63,000.00" vs "63000"; judge bunu doğru sayar).
