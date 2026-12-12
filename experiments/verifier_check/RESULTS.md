# Verifier ön ölçümü (2026-12-04)

> **v4 notu (2026-12-12): bu sayılar mevcut kurulum için geçerli değil.**
> - Aşağıdaki bölge ve hesap çağrıları **Claude Haiku 5.5** ile yapıldı. Sistem artık yerel Qwen kullanıyor
>   (bölge: qwen3-vl:8b-instruct, hesap: qwen3:8b). **Qwen ölçümü bekleniyor**:
>   `python -m experiments.verifier_check.<ocr|chart|counting>_gold_check --config configs/kaggle.yaml --split dev`
>   (ve aynısı `--second-look` ile).
> - Eşikler ve kurallar aynı item'larda ayarlandı (100 chart, 50 OCR; bir kısmı test bölmesinde). Sayılar
>   **iyimserdir**; v4 betikleri varsayılan olarak yalnızca dev bölmesini ölçer.
> - Gerçek dev koşusunda (v3, Qwen) verifier'lar 63 taslağın hiçbirini reddetmedi; yanlış taslakların 39'unda
>   "doğrulanamadı" dedi (kapsam ~%3). Bkz. docs/SONUCLAR_dev.md.

Hafta 5 ölçümünün erken hali. Gerçek ajan trace'leri yerine sabit adaylar kullanıldı:
- **gold:** doğru cevap. İdeal sonuç onay; ret = yanlış ret.
- **yanlış adaylar** (ideal sonuç ret; onay = yanlış onay):
  - Chart: gold'a sayısal olarak en yakın yanlış şık (en zor durum).
  - OCR, beş tür (gözden geçirmeden sonra eklendi; ilk ölçümde yalnızca "bozuk" vardı):

    | Tür | Örnek (gold "6980") | Neyi sınar |
    |---|---|---|
    | format | "2019-2020" -> "2019–2020", "ABC" -> "abc" | noktalama farkı: ret OLMAMALI |
    | bozuk | "6950" | tek karakter hatası |
    | kısaltılmış | "698" | eksik okuma; eski sürüm bunu alt dize diye onaylardı |
    | uzatılmış | "69807" | fazla okuma |
    | başka metin | görseldeki başka bir satır | yanlış satırı okumak |

"Doğrulanamadı" ret değildir: loop ajanın cevabını korur (`stopped_by="unverifiable"`).
Trace boş verildi, yani ajanın kırptığı bölgeler kullanılmadı. Bölge ve hesap LLM'i Claude Haiku 5.5.

**Uyarı:** eşikler ve kurallar bu 100 chart ve 50 OCR item'ında ayarlandı (kod yorumlarında chart_5,
ocr_14, ocr_15 gibi örnekler geçiyor). Buradaki sayılar iyimserdir; asıl ölçüm Hafta 5'te B'nin dev
bölmesindeki, ayarlamada kullanılmamış item'larda yapılmalı. Onay ve ret sayıları da küçük (tek
haneli), oranlar için güven aralığı geniş.

## OCR verifier (50 item)

`python -m experiments.verifier_check.ocr_gold_check --llm-model claude-haiku-5-5 --tag haiku_v3`

| Aday | n | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|---:|
| Gold | 50 | 4 | **0** | 46 |
| Format farkı (noktalama/harf büyüklüğü) | 50 | 4 | **0** | 46 |
| Bozuk (1 karakter) | 50 | **0** | 1 | 49 |
| Kısaltılmış | 50 | **0** | 0 | 50 |
| Uzatılmış | 50 | **0** | 1 | 49 |
| Görseldeki başka metin | 28 | **1** | 0 | 27 |

- Onaylanan gold: ocr_14, ocr_20, ocr_34, ocr_35. Retler ocr_22'de (bozuk ve uzatılmış, ikisi de doğru).
- Kalan tek yanlış onay ocr_15: gold tek harf ("B"), LLM'in gösterdiği bölge uzun ve çok satırlı; o
  bölgedeki başka bir satır onaylandı.
- LLM çağrısı 278 (bölge adımı; aday başına), maliyet $0.054.
- **Gözden geçirmeden sonra değişenler** (önceki sürümün aynı adaylarla ölçümü, LLM'siz):
  - Eski sürüm adayı herhangi bir metnin İÇİNDE bulunca onaylıyordu ("2012" içindeki "12"). Kısaltılmış
    adayların 2'si böyle onaylandı. Artık yalnızca bütün kelime/sayı eşleşmesi sayılır.
  - Eski sürüm metin görselde HERHANGİ bir yerde varsa onaylıyordu. Görseldeki başka satırlar 28'de 9
    kez onaylandı. Artık onay için metnin, LLM'in soruya göre gösterdiği bölgede olması gerekir
    (bölgede okunması ya da tüm görselde bulunan kutusunun bölgenin içinde olması). "Üçüncü satır"
    gibi konumsal sorularda bölgede başka satır da varsa doğrulanamadı.
  - Bedeli: LLM bölgesi olmadan OCR verifier artık hiç onay vermez; gold onayı 5'ten 4'e indi.
- Daha eski sürüm geçmişi:
  - Yalnızca OCR, LLM bölgesi yok: gold onay 5, bozuk onay 3.
  - LLM bölgesi + "yakın eşleşme = gürültü, onayla" kuralı: gold onay 7, bozuk onay 5. Kaldırıldı.

## Chart verifier (100 item)

`python -m experiments.verifier_check.chart_gold_check --llm-model claude-haiku-5-5 --tag haiku_v5`

| Sürüm | Olgu çıkan grafik | Gold: onay / ret / doğrulanamadı | Yanlış şık: onay / ret / doğrulanamadı |
|---|---:|---|---|
| v1 (ilk) | 57/100 | 2 / **0** / 98 | **0** / 6 / 94 |
| v3 (kapsam iyileştirmeleri) | 86/100 | 5 / 1 / 94 | 1 / 6 / 93 |
| v4 (pasta hassasiyeti) | 86/100 | 5 / 0 / 95 | 0 / 6 / 94 |
| **v5 (gözden geçirme düzeltmeleri)** | **86/100** | **5 / 0 / 95** | **0 / 7 / 93** |

- v3'teki kapsam iyileştirmeleri:
  - tarih eksenleri (ay/gün; Gantt süreleri);
  - işaretçisiz çizgilerin renkle izlenmesi;
  - OCR'ın bozduğu tek bir tick etiketini atan eksen uydurma;
  - yapışık/gürültülü tick etiketlerinin bölünmesi ve 2x yeniden okunması;
  - düşük kontrastlı pastalar;
  - sayım modu.
- v3'ün tek hatası chart_5 (pasta, gold %8): alan payı %7.2 ölçüldü, %5 bandında yalnızca 7.5 kaldı.
  v4'te pasta payları için bant, payın mutlak hatasına göre genişledi.
- v5 (gözden geçirmeden sonra):
  - Okuma hatası her sayı için ayrı tahmin edilir (eksenden okunan: eksen aralığının %1'i; pasta:
    ±1 puan; basılı etiket: 0) ve ifade üzerinden yayılır. Farklar ve oranlarda bant doğru genişler
    (52 - 48 gibi).
  - "Sayılar olgulardan gelmeli" denetimi artık piksel koordinatlarını ve görsel boyutunu kaynak
    saymaz; `1e3`, `0x10` gibi yazımlar reddedilir.
  - Hesap hataları (`sqrt(-1)`, taşma, iç içe üs) "doğrulanamadı" olur; eskiden loop'a hata olarak
    sızıyordu.
  - Şık harfi olmayan aday ("I think twenty") reddedilmez; "Answer: B" tanınır.
  - "Hangisi en yüksek?" gibi etiket cevapları artık hiç reddedilmez (yakın değerleri ayırt edemeyiz).
  - Yüzde/oran birimi iki yönde de uyuyorsa (×100 ve ÷100) belirsiz sayılır.
  - Sonuç: aynı onaylar; chart_88'de doğru bir ret daha (öneri yok, üç makul şık listelendi).
- Onaylananlar: chart_1, 7, 13, 27, 37. Retlerin 4'ünde öneri gold şık; gold olmayan şık hiç önerilmedi.
- Gold için "doğrulanamadı" nedenleri (v4; v5'te aynı dağılım):

  | Neden | Sayı |
  |---|---:|
  | Olgular soru için yetersiz (hesap LLM'i söyledi) | 66 |
  | Desteklenen öğe yok | 14 |
  | Şıklar bant içinde birbirine çok yakın | 12 |
  | Hesaplanan değer hiçbir şıkka uymuyor | 2 |
  | Diğer (boş etiket) | 1 |

- Kalan darboğaz algı değil, olguların soruya yetmemesi: seri/lejant eşleştirme, alt grafikler.
- LLM çağrısı 172, maliyet ~$0.05 (Haiku).

## OCR verifier: LLM okuyucu (ablation kolu)

`python -m experiments.verifier_check.ocr_gold_check --llm-model claude-haiku-5-5 --llm-read --tag haiku_llmread_v2`

`verifiers.ocr.llm_read: true` ile, OCR karar veremezse LLM bulunan bölgeyi iki farklı kırpımda (sıkı;
%50 genişletilmiş + CLAHE) okur. İki okuma aynıysa karar ona göre verilir, farklıysa "doğrulanamadı".

| Aday | Varsayılan (yalnızca OCR): onay / ret | + LLM okuyucu: onay / ret |
|---|---|---|
| Gold | 4 / **0** | 8 / **5** |
| Format farkı | 4 / **0** | 8 / **5** |
| Bozuk | **0** / 1 | **0** / 12 |
| Kısaltılmış | **0** / 0 | **1** / 10 |
| Uzatılmış | **0** / 1 | **0** / 12 |
| Görseldeki başka metin (28) | **1** / 0 | **1** / 8 |

- Kapsam çok artıyor (yanlış adayların ~%25'i reddediliyor) ama 5 yanlış ret var: ocr_15, ocr_28,
  ocr_36 (26 / 25), ocr_37, ocr_43 (gold'un kendisi yazım hatalı: "Dumplinp").
- Gözden geçirme sırasında bu kolda da alt dize hatası bulundu: kısaltılmış aday, LLM okumasının içinde
  geçtiği için onaylanıyordu (7/50). Düzeltildi; kalan 1 (ocr_35) LLM'in kendisi "EXHIBITION" okuyor.
- İki okuma aynı modelden geldiği için tutarlılık doğruluğu garanti etmiyor; ayrıca bu kol ajanın
  VLM'inden bağımsız değil.
- **Karar:** varsayılan kapalı (`llm_read: false`). Raporda ablation kolu: "yüksek kapsam, %10 yanlış
  ret" ile "düşük kapsam, sıfır yanlış ret" arasındaki ödünleşim.
- LLM çağrısı 812, maliyet $0.13.

## Yorum

1. **Hassasiyet yüksek, kapsam düşük.** Varsayılan ayarlarla iki verifier da bu kümede hiç yanlış ret
   üretmedi; yanlış onay 1 (OCR, 28 "başka metin" adayından). Ama cevapların yalnızca %5–10'unu
   doğrulayabiliyor.
2. **Ablation'a etkisi:** verifier'ın katkısı kapsamla sınırlı kalacak. Ret ürettiği ender durumlarda
   güvenilir; çoğu soruda loop verifier'sız gibi davranır. Rapor bunu "verifier yanılmıyor ama az
   konuşuyor" diye sunmalı.
3. **Ölçüm tasarımı önemli:** ilk ölçüm yalnızca "bir karakteri bozuk" adayları kullanıyordu ve iki
   ciddi yanlış onay türünü (alt dize, yanlış satır) hiç göremiyordu. Hafta 5'te gerçek ajan cevapları
   bu türleri doğal olarak içerecek.
4. **Kapsamı artırma denemeleri:**
   - Chart: algı iyileştirmeleri olgu çıkan grafik sayısını 57'den 86'ya çıkardı, onayı 2'den 5'e.
   - OCR: LLM okuyucu kapsamı artırıyor ama yanlış ret getiriyor; ablation kolu olarak kalıyor.

## Uçtan uca deneme (4 item, Haiku planner + verifier'lar, $0.01)

| Item | Final | Gold | Durma |
|---|---|---|---|
| chart_37 | B | B | **verified** (kâr yeniden hesaplandı: 1406 → yalnızca B %5 içinde) |
| chart_25 | A | A | unverifiable (oran 1.55; 1.5 ve 1.6 ikisi de %5 içinde) |
| ocr_19 | 130 | 130 | unverifiable |
| ocr_7 | MH02PN6980 | MH02DN6980 | unverifiable (OCR "DN"yi de güvenle okuyamıyor) |
