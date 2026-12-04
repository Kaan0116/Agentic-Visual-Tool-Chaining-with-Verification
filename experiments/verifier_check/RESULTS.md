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

`python -m experiments.verifier_check.chart_gold_check --llm-model claude-haiku-5-5`

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold şık | 2 | **0** | 98 |
| En yakın yanlış şık | **0** | 6 | 94 |

- Retlerin 2'sinde öneri gold şık, 4'ünde birden çok makul şık listelendi.
- Gold olmayan şık hiç önerilmedi. İlk sürümde bantta birden çok şık varken en yakını öneriliyordu;
  bu 3/6 durumda gold değildi, düzeltildi.
- Olgu çıkarılabilen grafik: 57/100.
- Gold için "doğrulanamadı" nedenleri:

  | Neden | Sayı |
  |---|---:|
  | Olgular soru için yetersiz (hesap LLM'i söyledi) | 45 |
  | Desteklenen öğe yok | 43 |
  | Şıklar %5'ten yakın | 9 |
  | Etiket olgularda yok | 1 |

- LLM çağrısı 114, maliyet $0.043.

## Yorum

1. **Hassasiyet yüksek, kapsam düşük.** İki verifier da bu kümede hiç yanlış ret ve yanlış onay
   üretmedi. Ama cevapların yalnızca %5–10'unu doğrulayabiliyor.
2. **Ablation'a etkisi:** verifier'ın katkısı kapsamla sınırlı kalacak. Ret ürettiği ender durumlarda
   güvenilir; çoğu soruda loop verifier'sız gibi davranır. Rapor bunu "verifier yanılmıyor ama az
   konuşuyor" diye sunmalı.
3. **Kapsamı artırma yolları** (Hafta 3–4 devamı):
   - Chart: eksen okumasını sağlamlaştırmak (OCR'ın bozduğu tick etiketleri, ör. chart_61 "1540").
     İşaretçisiz çizgiler için renk takibi. Yatay çubuk kategorileri.
   - OCR: LLM'e bölgeyle birlikte metni de okutmak ve iki kırpımda tutarlılık aramak. Bu, ajanın
     VLM'inden bağımsızlığı azaltır; ablation'da ayrı bir kol olarak ölçülmeli.

## Uçtan uca deneme (4 item, Haiku planner + verifier'lar, $0.01)

| Item | Final | Gold | Durma |
|---|---|---|---|
| chart_37 | B | B | **verified** (kâr yeniden hesaplandı: 1406 → yalnızca B %5 içinde) |
| chart_25 | A | A | unverifiable (oran 1.55; 1.5 ve 1.6 ikisi de %5 içinde) |
| ocr_19 | 130 | 130 | unverifiable |
| ocr_7 | MH02PN6980 | MH02DN6980 | unverifiable (OCR "DN"yi de güvenle okuyamıyor) |
