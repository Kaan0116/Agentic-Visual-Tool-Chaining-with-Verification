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
- `restore.py`: **görsel onarımı** (v5). Verifier'lar artık orijinal görseli değil, kendi teşhisleriyle onarılmış
  görseli okur; ayrıntı aşağıda.
- `locate.py`: LLM'den bölge isteme. Koordinat konvansiyonu deneyle seçildi: model görselin
  GÖRDÜĞÜ boyuttaki pikselini verir, ölçekleme kodda yapılır (`experiments/coord_frames/FINDINGS.md`).
- `safe_math.py`: `eval` yerine AST tabanlı aritmetik.

## Görsel onarımı (`restore.py`, v5)

VTC-Bench görselleri bilerek bozulmuş (karanlık, tuz-biber gürültüsü, 90/180° dönük, aynalı). Verifier'lar
orijinal görseli okuduğu için kendi OCR'ları / grafik çıkarımları hiçbir şey bulamıyor, Haiku dev koşularında
kararların ~%93'ü "doğrulanamadı" oluyordu. `restore(image)` bozulmayı **yalnızca görselden** teşhis eder
(trace, soru ve aday cevap kullanılmaz: bağımsızlık korunur) ve geri alır:

| Adım | Teşhis | Onarım |
|---|---|---|
| Pozlama | parlaklık aralığı (p0.5–p99.5) < 150 ve görselde parlak hiçbir şey yok (p99.5 < 200) | doğrusal seviye germe (kazanç ≤ 16; ≥ 4 ise 3x3 Gauss) |
| Tuz-biber | yalıtılmış uç piksel oranı ≥ %6: kesin; %0.8–6: şüpheli (tarama deseni, ince ızgara da olabilir) | medyan 5x5; şüphelide medyan 3x3 yalnızca OCR tanıma puanını ≥ %10 artırıyorsa |
| Dönme | metin satırı kutularının en-boy oranı + RapidOCR satır açı sınıflayıcısı (0/180) oylaması; kazanan açı oyların ≥ %65'i ve yeterli ağırlıkta olmalı | 90'ın katı kadar döndürme |
| Ayna | yatay çevrilmiş görselin OCR tanıma puanı ≥ 1.3 kat ve ≥ 5 puan fazla; ya da ≥ 3 puan fazla + açı oyları aynalı tarafta belirgin daha tutarlı | yatay çevirme (dönmeden önce) |

Kanıt zayıfsa (az metin, yakın puanlar, "aynalı da olabilir") görsel olduğu gibi bırakılır. Sonuç görsel
başına önbellekte. Düzeltilmeyenler: 90'ın katı olmayan eğiklik, bulanıklık, parlama, aşırı pozlama.

Dev (71 görsel) teşhis dökümü: `python -m experiments.verifier_check.restore_check`. Referans araç zincirinde
Rotate/Flip olan ve metni okunabilen görsellerin hepsinde yön doğru bulundu; yanlış çevirme/döndürme yok
(ayrıntı: `experiments/verifier_check/RESULTS.md`).

Kullanım: OCR ve chart `restore(image)`, counting `restore(image, orientation=False)` (sayım yönden bağımsız).
Kapatmak için `verifiers.<ocr|chart|counting>.restore: false`.

## OCR verifier (`ocr.py`)

Aday metin, sorunun işaret ettiği yerde, verifier'ın kendi OCR'ıyla okunabiliyor mu?

**Okumalar:** tüm görsel + ajanın kırptığı bölgeler (trace'teki crop/resize adımları orijinal
koordinata çevrilir). Ajanın flip/rotate adımları ve sorudaki "mirrored" ipucu uygulanır. Her bölge iki
ön işlemeyle okunur: (a) büyütme + adaptive threshold, (b) CLAHE. Ayrıca LLM'e **soruya göre** bölge
sorulur (aday gösterilmez), o bölge kesilip aynı şekilde okunur. Okumalar ajanın VLM'inden bağımsızdır
ama birbirlerinden değil (aynı pikseller).

**Karar:**

| Durum | Sonuç |
|---|---|
| Aday, LLM'in gösterdiği bölgede bütün kelime/sayı olarak okunuyor (ya da tüm görselde bulunan kutusu o bölgenin içinde) | onay |
| Aday görselde var ama o bölgede değil (yanlış satır olabilir); ya da konumsal soruda ("üçüncü satır") bölgede başka satır da var | doğrulanamadı |
| En az iki güvenli okuma (OCR güveni ≥ 0.8) adaydan harf/rakam olarak farklı aynı metni gösteriyor | ret + öneri |
| Yakın ama birebir olmayan okuma, başka bir kelimenin parçası ("2012" içinde "12"), tek karakterlik cevap, ya da hiçbir benzer metin yok | doğrulanamadı |

- **Onarılmış görünüm (v5):** yukarıdaki okumalar önce onarılmış görselde yapılır; LLM bölgesi de onarılmış
  görselde sorulur. Karar çıkmazsa orijinal görselde eski yol denenir (bölge geometrik olarak geri çevrilir,
  ikinci LLM çağrısı yok). Görsel döndürülmüş/aynalanmışsa orijinal görünümden gelen **ret sayılmaz**.
- **Benzer karakterler (v5):** alternatif adaydan yalnızca OCR'ın ayıramadığı karakterlerde (0/O/D, 1/I/l, 5/S,
  8/B, 2/Z, 6/G) farklıysa ret değil doğrulanamadı. Dev: doğru plaka "GJ01DY6855", "GJ010Y6855" okunduğu için
  reddediliyor ve ajan yanlış öneriye geçiyordu.
- **Bölgede başka sayılar (v5):** sayısal aday bölgede okunsa da, bölgede başka sayılar da varsa (besin tablosu,
  fiş) onay yok: hangisinin sorulan değer olduğu bilinmiyor.
- Noktalama, tire türü ve aksan farkı ("2019–2020" / "2019-2020") ret sebebi değildir.
- LLM bölgesi kapalıysa (`llm_region: false`) OCR verifier hiç onay vermez: metnin görselde bir yerde
  geçmesi cevap olduğunu göstermez.

**Ön ölçüm** (50 OCR item'ı, trace yok, bölge adımı Haiku 5.5; ayrıntı
`experiments/verifier_check/RESULTS.md`):

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold | 4 | **0** | 46 |
| Bozuk / kısaltılmış / uzatılmış (150) | **0** | 2 | 148 |
| Görseldeki başka metin (28) | **1** | 0 | 27 |

- Kapsam düşük (%8). VTC-Bench OCR görselleri bilerek zor (ayna, döndürülmüş, eğri, çok küçük yazı)
  ve OCR motoru bunların çoğunu okuyamıyor.
- Gözden geçirmede bulunan iki yanlış onay türü düzeltildi: alt dize eşleşmesi ("6980" yerine "698")
  ve görseldeki başka bir satırı onaylamak (28'de 9'dan 1'e).
- Maliyet: doğrulama başına ~$0.0002 (Haiku), 1 LLM çağrısı. OCR sonuçları görsel başına önbellekte.

**İsteğe bağlı LLM okuyucu** (`verifiers.ocr.llm_read`, varsayılan kapalı): yukarıdaki okumalar sonuç
vermezse LLM bulunan bölgeyi iki farklı kırpımda okur (sıkı; %50 geniş + CLAHE). İki okuma aynı değilse
doğrulanamadı; aynıysa adayla (bütün kelime) eşleşme onay, farklılık ret + öneri. Aynı 50 item'da:
gold 8 onay / **5 ret**, yanlış adaylar 1 onay / 42 ret (178 adaydan). Kapsam artıyor ama yanlış ret de geliyor ve ajanın VLM'inden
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

**Karar.** Bant = en az %5 (`rel_tol`), ama okuma hatası daha büyükse o. Okuma hatası her sayı için
ayrı tahmin edilir ve ifade üzerinden yayılır:

- eksenden okunan değer: eksen aralığının %1'i (`axis_err_frac`);
- pasta payı: ±1 yüzde puanı (`pie_abs_pp`);
- basılı etiket ve OCR metni: 0.

Böylece 52 - 48 gibi farklarda bant doğru genişler. Yüzde/oran birimi şıklara göre eşlenir; iki yönde de
uyuyorsa belirsiz sayılır.

| Hesaplanan değerin bandında | Sonuç |
|---|---|
| Yalnızca ajanın şıkkı | onay |
| Ajanın şıkkı yok, tek bir başka şık var | ret + o şık önerilir |
| Ajanın şıkkı yok, birden çok başka şık var | ret, öneri yok (makul şıklar listelenir) |
| Ajanın şıkkı ve başka şık(lar) | doğrulanamadı (şıklar okuma hassasiyetinden yakın) |
| Hiçbir şık; aday bir şık değil; olgular yetersiz; desteklenmeyen grafik; hesap hatası | doğrulanamadı |
| Etiket cevabı ("hangisi en yüksek?") ajanınkinden farklı | doğrulanamadı (asla ret: yakın değerler ayırt edilemez) |

- **Onarım (v5):** olgular onarılmış görselden çıkarılır. Yalnızca fotometrik onarım yapıldıysa ve karar
  çıkmadıysa orijinal de denenir; döndürülmüş/aynalı görselde denenmez.
- **Bağlanmamış sayılar (v5):** ifadedeki bir sayı yalnızca serbest OCR metnine dayanıyorsa (hiçbir çubuğa,
  dilime, eksene bağlı değil) karar verilmez. Hesap LLM'i böyle sayıları sorulan öğeyle yalnızca okuma sırasına
  bakarak eşleştirir; akış/infografik grafiklerde yanlış çıkar (dev chart_66: gold şık reddedildi).
- **Sıra eksenleri (v5):** tick'leri ardışık tam sayı olan eksenlerden (ay/hafta numarası) okunan değerlerin
  hatası en az yarım birimdir (etiket hücrenin ortasını mı kenarını mı gösteriyor bilinmez; dev chart_19).
- **Pasta payları:** küçük dilimlerde ±1 puan %5'ten büyüktür. Bu kural chart_5'teki yanlış reddi giderdi
  (gerçek %8, ölçülen %7.2).
- **Hesap güvenliği:** ifadedeki her sayı olgulardaki bir DEĞERE dayanmalı (piksel koordinatı, görsel
  boyutu sayılmaz); yalnızca düz ondalık yazım (`1e3`, `0x10` reddedilir); ara sonuçlar sınırlı.
- **İstem:** olgular `<facts>` içinde verilir; grafikteki yazılar talimat sayılmaz.
- **Sayım soruları** ("how many", "count", "number of") ve makul bir öğe sayısı: yalnızca birebir eşleşme
  onaylar, uyuşmazlık doğrulanamadı olur (CV sayımı üst üste binen öğeleri kaçırabilir).

- **Desteklenen:** dikey/yatay çubuk (yığılmış, şelale, Gantt), çizgi (işaretçili ya da düz), pasta/halka,
  basılı veri etiketi olan her grafik.
- **Desteklenmeyen** (doğrulanamadı döner): 3B, logaritmik eksen, harita, radar, dağılım, ısı haritası.

**Ön ölçüm** (100 chart item'ı, hesap LLM'i Haiku 5.5; `experiments/verifier_check/RESULTS.md`):

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold şık | 5 | **0** | 95 |
| En yakın yanlış şık | **0** | 7 | 93 |

- Retlerin 4'ünde gold şık önerildi; gold olmayan şık hiç önerilmedi.
- Olgu çıkarılabilen grafik: 86/100 (ilk sürümde 57). Doğrulanamayanların çoğunda (66) olgular sorunun
  gerektirdiği değeri içermiyor.

## Counting verifier (`counting.py`)

Ajanın sayısı, klasik CV ile **bağımsız** hesaplanan sayıyla tutuyor mu?

**Hedef tanımı:** sorudan nesnenin rengi, koyu/açık oluşu ve "renk/parlaklıkla ayrılabilir mi" bilgisi
çıkarılır. Bu iş ayrı bir LLM çağrısıyla yapılır (`verifier_counting_spec`); çağrı yalnızca soru metnini
görür, görseli ve aday cevabı görmez. LLM kapalıysa ya da hata verirse anahtar kelime sezgisi kullanılır.
Kalabalık, yüz, araç, hayvan sahneleri ve satranç kesişimleri "CV ile sayılamaz" sayılır.

**Sayım:** ön plan maskesi (isimli HSV rengi ve/veya Otsu) üzerinde üç tahmin: bağlı bileşen sayısı,
watershed ile ayrılmış bileşen sayısı, toplam alan / tipik nesne alanı. Ajanın kendi araç sayıları
kullanılmaz, yalnızca `evidence["agent_tool_counts"]` içinde kaydedilir.

**Karar:**

| Durum | Sonuç |
|---|---|
| Hedef CV ile sayılamaz / maske yok / CV sayısı `min_count`'tan az | doğrulanamadı |
| Bağımsız sayımlar arasındaki yayılım > `max_spread` (yapışık veya üst üste nesneler) | doğrulanamadı |
| Bant (`[min x (1-rel_tol) - 1, max x (1+rel_tol) + 1]`) içinde YALNIZCA ajanın şıkkı var | **onay** |
| Ajanın şıkkı bantta değil, bantta tek bir başka şık var | **ret**, o şık önerilir |
| Bantta birden çok şık var ya da hiç şık yok | doğrulanamadı |

Şıksız sorularda (`counting_69`) aynı kural ajanın sayısına uygulanır; ret önerisi CV medyanıdır.

**v5:** sayım, fotometrik olarak onarılmış görselde yapılır (karanlık görselde Otsu anlamsız). **İz tutarlılığı
artık ret vermez** (varsayılan `trace_reject: false`): Haiku dev koşularında (h0–h8) bu retlerin 39'undan 29'u
doğru cevabı reddetti, "doğru" 10 rette de önerilen şık gold değildi. Çelişki kanıta yazılır
(`evidence["trace_votes"]`, `trace_note`), karar "doğrulanamadı" kalır.

**Dev ölçümü** (LLM'siz sezgisel hedef, gold şık ve gold'a en yakın yanlış şık; 26 item):
`python -m experiments.verifier_check.counting_gold_check --no-llm`

| Aday | Onay | Ret | Doğrulanamadı |
|---|---:|---:|---:|
| Gold | 1 | **0** | 25 |
| En yakın yanlış şık | **0** | 1 | 25 |

Yanlış onay ve yanlış ret yok, ama kapsam çok düşük (26 sorunun 2'sinde karar veriyor). Dev'deki
counting sorularının çoğu gerçek fotoğraf; sayıldığı denen 9 sorunun 7'sinde bağımsız sayımlar birbirini
tutmuyor (pirinç/kuş yığınları). Ablation'da counting için verifier'ın katkısının küçük çıkması beklenir.

## Config (`config.yaml` → `verifiers`)

```yaml
verifiers:
  llm_model: null        # verifier LLM çağrıları için model; null = llm.model
  ocr:
    llm_region: true     # ucuz okumalar yetmezse LLM'den bölge iste
    confident: 0.8       # ret için gereken OCR güveni (Hafta 5'te dev kümesinde ayarlanacak)
    llm_read: false      # ablation: LLM bölgeyi iki kırpımda okur (kapsam artar, yanlış ret de gelir)
    restore: true        # v5: okumadan önce görseli onar (kodda varsayılan; config.yaml'da yazılı değil)
  chart:
    rel_tol: 0.05
    pie_abs_pp: 1.0      # pasta payı ölçüm hatası (yüzde puanı)
    axis_err_frac: 0.01  # eksenden okunan değerin hatası (eksen aralığının oranı)
    restore: true        # v5 (kodda varsayılan)
  counting:
    llm_spec: true       # hedef tanımı için LLM (yalnızca soru metni); false = anahtar kelime sezgisi
    rel_tol: 0.05
    max_spread: 0.15     # bağımsız CV sayımları arasında izin verilen yayılım
    min_count: 3
    fg_range: [0.003, 0.6]
    restore: true        # v5 (kodda varsayılan): pozlama + tuz-biber onarımı
    trace_check: true    # ajanın kendi sayım araçlarıyla çelişkiyi kanıta yaz
    trace_reject: false  # v5: çelişki ret OLMASIN (true = eski davranış; dev'de isabet %26)
```

## Test

```bash
pytest tests/test_verifier_ocr.py tests/test_verifier_chart.py tests/test_verifier_counting.py tests/test_verifier_restore.py tests/test_safe_math.py tests/test_verifier_base.py -q
```

Testler API çağırmaz (LLM adımları mock).

## Açık işler

- **Eşikler bu 150 item'da ayarlandı:** Hafta 5 ölçümü ayarlamada kullanılmamış item'larda yapılmalı.
- **"Doğrulanamadı" ret değildir:** `verifiers.base.is_unverifiable(vr)` ile ayırt edin. Demo bunu
  ayrı gösteriyor, `eval/verifier_stats.py` de ayrı sayıyor. Verifier içindeki beklenmeyen bir hata
  loop'ta `planner_stop` + `step.error="verifier_error"` olur; `verifier_stats` bunu "hata" sayar.
- **Hafta 5 ölçümü:** dev koşusunun trace'leriyle `python -m eval.verifier_stats runs/<koşu>` (doğru
  onay / yanlış onay / doğru ret / yanlış ret, kategori başına, hata örnekleriyle). `confident`,
  `rel_tol`, `max_spread` buna göre yalnızca dev'de ayarlanacak.
- **Chart kapsamı:** sonraki darboğaz algı değil, olguların soruya yetmemesi (seri/lejant eşleştirme,
  alt grafikler).
- **OCR LLM okuyucu:** ablation'da ayrı kol; yanlış ret oranı dev kümesinde yeniden ölçülmeli.


## Second look (v4, ablation kolu)

`verifiers/second_look.py`, config `verifiers.second_look: true` (CLI `agent.run --second-look`) iken registry
kategori verifier'ını sarar: bağımsız kontrol "doğrulanamadı" derse aynı VLM'e aday cevabı GÖSTERMEDEN iki okuma
yaptırılır (orijinal görsel; soruyla ilgili bölgenin büyütülmüş kırpımı, farklı ifadelerle). İki okuma tutarlı ve
adayla aynıysa onay, tutarlı ama farklıysa ret + öneri, tutarsızsa doğrulanamadı. Kararlar
`evidence["source"] = "second_look"`; `eval.verifier_stats` ayrı raporlar. **Bağımsız değildir** (planner ile aynı
model): varsayılan sistemin parçası değil, `agent_verif2_strict` kolu olarak ölçülür.

Bölge isteği (`verifiers/locate.py`) `verifiers.coord_frame`'e (null = `agent.coord_frame`) uyar: `norm1000`'de
0–1000 göreli kutu istenir (Qwen3-VL), `pixel`'de modelin gördüğü görselin pikseli (Claude).
