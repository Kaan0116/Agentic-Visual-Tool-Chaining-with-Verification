# Verifier ön ölçümü (2026-12-04)

Hafta 5 ölçümünün erken hali. Gerçek ajan trace'leri yerine sabit adaylar kullanıldı:
- **gold:** doğru cevap. İdeal sonuç onay; ret = yanlış ret.
- **bozuk / yanlış:**
  - OCR'da gold'un bir karakteri değiştirildi.
  - Chart'ta gold'a sayısal olarak en yakın yanlış şık kullanıldı (en zor durum).
  - İdeal sonuç ret; onay = yanlış onay.

"Doğrulanamadı" ret değildir: loop ajanın cevabını korur (`stopped_by="unverifiable"`).
Trace boş verildi, yani ajanın kırptığı bölgeler kullanılmadı. Gerçek koşuda kapsam biraz daha
iyi olabilir. Bölge ve hesap LLM'i Claude Haiku 5.5.

## OCR verifier (50 item)

`python -m experiments.verifier_check.ocr_gold_check --llm-model claude-haiku-5-5 --tag haiku_v2`

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold | 5 | **0** | 45 |
| Bir karakteri bozuk | **0** | 1 (gold'u önerdi) | 49 |

- LLM çağrısı 95, maliyet $0.018, doğrulama başına medyan 0.8 sn.
- Sürüm geçmişi (aynı veri):
  - Yalnızca OCR, LLM bölgesi yok: gold onay 5, bozuk onay 3.
  - LLM bölgesi + "yakın eşleşme = gürültü, onayla" kuralı: gold onay 7, bozuk onay 5.
  - Bu kural yanlış onayların 4/5'ini üretiyordu; kaldırıldı (bugünkü sürüm).

## Chart verifier (100 item)

`python -m experiments.verifier_check.chart_gold_check --llm-model claude-haiku-5-5 --tag haiku_v4`

| Sürüm | Olgu çıkan grafik | Gold: onay / ret / doğrulanamadı | Yanlış şık: onay / ret / doğrulanamadı |
|---|---:|---|---|
| v1 (ilk) | 57/100 | 2 / **0** / 98 | **0** / 6 / 94 |
| v3 (kapsam iyileştirmeleri) | 86/100 | 5 / 1 / 94 | 1 / 6 / 93 |
| **v4 (bugünkü)** | **86/100** | **5 / 0 / 95** | **0 / 6 / 94** |

- v3'teki kapsam iyileştirmeleri:
  - tarih eksenleri (ay/gün; Gantt süreleri);
  - işaretçisiz çizgilerin renkle izlenmesi;
  - OCR'ın bozduğu tek bir tick etiketini atan eksen uydurma;
  - yapışık/gürültülü tick etiketlerinin bölünmesi ve 2x yeniden okunması;
  - düşük kontrastlı pastalar;
  - sayım modu.
- v3'ün tek hatası chart_5 (pasta, gold %8): alan payı %7.2 ölçüldü, %5 bandında yalnızca 7.5 kaldı.
  Gold reddedildi, yanlış şık onaylandı.
- v4 düzeltmesi: pasta payından hesaplanan değerlerde bant, payın mutlak ölçüm hatasına (±1 puan) göre
  genişler. Küçük dilimde bu ~%14 göreli banttır; chart_5 artık "şıklar çok yakın, doğrulanamadı".
- v4'te ayrıca sayım modu yalnızca makul öğe sayıları için çalışır ("number of visitors = 3821" bir sayım
  değil, okunan değerdir).
- Onaylananlar: chart_1, 7, 13, 27, 37. Retlerin 4'ünde öneri gold şık; gold olmayan şık hiç önerilmedi.
- Gold için "doğrulanamadı" nedenleri (v4):

  | Neden | Sayı |
  |---|---:|
  | Olgular soru için yetersiz (hesap LLM'i söyledi) | 66 |
  | Desteklenen öğe yok | 14 |
  | Şıklar bant içinde birbirine çok yakın | 12 |
  | Hesaplanan değer hiçbir şıkka uymuyor | 2 |
  | Diğer (boş etiket) | 1 |

- Olgu çıkan grafik 57'den 86'ya çıktı ama onay yalnızca 2'den 5'e. Kalan darboğaz algı değil, olguların
  soruya yetmemesi: seri/lejant eşleştirme, alt grafikler, sorunun istediği belirli kategori.
- LLM çağrısı 172, maliyet ~$0.05 (Haiku).

## OCR verifier: LLM okuyucu (ablation kolu)

`python -m experiments.verifier_check.ocr_gold_check --llm-model claude-haiku-5-5 --llm-read --tag haiku_llmread`

`verifiers.ocr.llm_read: true` ile, ucuz OCR okumaları sonuç vermezse LLM bulunan bölgeyi iki farklı
kırpımda (sıkı; %50 genişletilmiş + CLAHE) okur. İki okuma aynıysa karar ona göre verilir, farklıysa
"doğrulanamadı".

| Kol | Gold: onay / ret / doğrulanamadı | Bozuk: onay / ret / doğrulanamadı |
|---|---|---|
| Yalnızca OCR (varsayılan) | 5 / **0** / 45 | **0** / 1 / 49 |
| OCR + LLM okuyucu | 9 / **5** / 36 | **0** / 11 / 39 |

- Kapsam artıyor (bozuk cevapların 11/50'si reddedildi, 5'inde gold önerildi) ama 5 yanlış ret var:
  ocr_15, ocr_28, ocr_36 (26 / 25), ocr_37, ocr_43 (gold'un kendisi yazım hatalı: "Dumplinp").
- İki okuma da aynı modelden geldiği için tutarlılık doğruluğu garanti etmiyor; ayrıca bu kol ajanın
  VLM'inden bağımsız değil.
- **Karar:** varsayılan kapalı (`llm_read: false`). Raporda ablation kolu olarak sunulmalı: "yüksek
  kapsam, %10 yanlış ret" ile "düşük kapsam, sıfır yanlış ret" arasındaki ödünleşim.
- LLM çağrısı 283, maliyet $0.045.

## Yorum

1. **Hassasiyet yüksek, kapsam düşük.** Varsayılan ayarlarla iki verifier da bu kümede hiç yanlış ret ve
   yanlış onay üretmedi. Ama cevapların yalnızca %5–10'unu doğrulayabiliyor.
2. **Ablation'a etkisi:** verifier'ın katkısı kapsamla sınırlı kalacak. Ret ürettiği ender durumlarda
   güvenilir; çoğu soruda loop verifier'sız gibi davranır. Rapor bunu "verifier yanılmıyor ama az
   konuşuyor" diye sunmalı.
3. **Kapsamı artırma denemeleri:**
   - Chart: algı iyileştirmeleri olgu çıkan grafik sayısını 57'den 86'ya çıkardı, onayı 2'den 5'e.
     Sonraki darboğaz olguların soruya yetmemesi.
   - OCR: LLM okuyucu kapsamı artırıyor ama yanlış ret getiriyor; ablation kolu olarak kalıyor.

## Uçtan uca deneme (4 item, Haiku planner + verifier'lar, $0.01)

| Item | Final | Gold | Durma |
|---|---|---|---|
| chart_37 | B | B | **verified** (kâr yeniden hesaplandı: 1406 → yalnızca B %5 içinde) |
| chart_25 | A | A | unverifiable (oran 1.55; 1.5 ve 1.6 ikisi de %5 içinde) |
| ocr_19 | 130 | 130 | unverifiable |
| ocr_7 | MH02PN6980 | MH02DN6980 | unverifiable (OCR "DN"yi de güvenle okuyamıyor) |
