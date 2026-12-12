# Dev bölmesi sonuçları ve v4 gerekçeleri

Dev bölmesi: 71 soru (OCR 15, Counting 26, Chart 30). Model: `qwen3-vl:8b-instruct` (planner, baseline, taslak) ve
`qwen3:8b` (verifier'ların metin çağrıları), Ollama, Kaggle T4 x2. Her ajan koşusu, **aynı oturumdaki** baseline'a
karşı eşleştirilmiş olarak karşılaştırıldı (McNemar). Sayılar ekibin Kaggle koşularından (v2: 2026-12-11, v3:
2026-12-12) alınmıştır; ham koşular `results_<tag>.zip` içindedir (repoya girmez).

## v2: naif araç zinciri

| | doğruluk |
|---|---|
| baseline | %38.0 |
| ajan (planner + araçlar + verifier) | **%23.9** |
| fark | −14.1 puan (McNemar p = 0.052) |

Neden: klasik CV sayımları (count_components, find_contours) doğal fotoğraflarda yanlış sayılar üretiyor; planner
bunlara takılıp doğru ilk izlenimini bozuyor. Ayrıca v2'de "kırpılmış görselde orijinal koordinat" düzeltmesi
(`_box_frame_fix`) 13 kez devreye girdi: planner koordinat çerçevesini sık karıştırıyor.

## v3: önce bak, sonra doğrula + strict kapı

| | doğruluk |
|---|---|
| baseline | %35.2 |
| ajan (taslak + strict kapı) | %35.2 |

- Kapı 15 değişikliği geri aldı: 4'ünde taslak doğru / planner yanlış, 1'inde tersi -> strict kapı **net +3 soru**.
- Verifier 63 taslağın **hiçbirini** reddetmedi; planner cevaplarına da 0 ret. Yanlış taslakların 39'unda
  "doğrulanamadı". Verifier kapsamı ~%3: **asıl darboğaz**. Verifier yanlış taslağı reddedemedikçe hiçbir kapı
  politikası sonucu değiştiremez; ajan yapı gereği baseline'a eşitlenir.
- Koşular arası gürültü: aynı prompt/seed ile iki baseline koşusu 71 sorunun **14'ünde** farklı cevap verdi
  (GPU'da paralel istek işleme). Karşılaştırmalar yalnızca aynı oturumdaki kollar arasında anlamlı.

Not: v3'ün "tam sistem − verifier'sız" farkı verifier'ın değil **kapının** etkisini ölçüyordu (kapı yalnızca verifier
açıkken çalışıyordu).

## v4: değişiklikler ve hangi bulguya cevap verdikleri

| Bulgu | v4 değişikliği | Ölçüm |
|---|---|---|
| Görsel modele 1024 px'e küçültülüp gidiyor, prompt orijinal pikselde koordinat istiyor; 235 görselin 95'i daha büyük; Qwen3-VL'nin doğal çerçevesi 0–1000 göreli | `agent.coord_frame: norm1000` (planner + OCR verifier bölge isteği); executor piksele çevirir, gözlemler aynı çerçevede | `experiments/coord_frames/run.py` Qwen ile (B kolu = norm1000); dev koşusunda `_auto_original` sayısı artık 0 olmalı |
| Küçük model ara sıra bozuk JSON yazıyor (boşa adım) | `llm.ollama.json_mode` (format=json); bağlam sınırına yaklaşan istemler `ctx_near_limit` | `eval.cost_report` |
| "tam sistem − verifier'sız" kapıyı ölçüyor | Kollar: `agent_free`, `agent_verif_free`, `agent_verif_strict`, `agent_verif_veto`, `agent_verif2_strict` aynı oturumda | `eval.ablation table`: komşu kol farkları + McNemar |
| Strict kapı net olumlu ama ajanı baseline'a eşitliyor | Varsayılan **strict kalır**; `veto` (yalnız açık ret geri alır) ayrı kol | Kapının geri aldığı cevapların karşı-olgusal sayımı (taslak doğru / planner doğru / ikisi de yanlış) |
| 8B planner her adımda 15 aracın şemasını okuyor; sayım araçları OCR/chart'ta işe yaramıyor | `agent.tools_by_category` (OCR 7, chart 7, counting 9 araç) | `eval.toolchain_analysis` (izin dışı aileler eksik sayılmaz) |
| Verifier kapsamı ~%3 | `verifiers.second_look` (aynı VLM'le, cevabı görmeden 2 okuma; **bağımsız değil**), ayrı kol | `eval.verifier_stats` (kaynak = second_look ayrı; taslak kararları da sayılır) |
| Verifier ölçümleri Haiku ile, ayarlamada kullanılan item'larda | `experiments/verifier_check/*` Ollama ile, varsayılan `--split dev`, `--second-look` açık/kapalı | RESULTS.md'deki tablo Qwen ile yeniden |
| Aynı ayarla 14/71 soru değişiyor | `llm.ollama.deterministic` (NUM_PARALLEL=1), `REPEAT=k` baseline tekrarı | `eval.noise` |

## v4 dev koşusu

```bash
# Kaggle (Save & Run All):
!REPEAT=2 bash kaggle/run_dev_parallel.sh v4 dev 6
```

Sonuçlar geldiğinde buraya eklenecek: ablation tablosu, komşu kol farkları, final_from dağılımı, kapı
karşı-olgusalı, verifier ölçümü (taslak + planner, kaynağa göre), gürültü tablosu.

Yorumlarken:
- Kollar arasındaki fark, `eval.noise`'ın gösterdiği aynı-ayar değişiminden (v3'te 14/71) küçükse gürültü olabilir.
- `agent_verif_strict` yine baseline'a çok yakın çıkarsa nedeni büyük olasılıkla hâlâ verifier kapsamıdır; bunu
  `final_from` (kaç cevap `kept_draft`) ve verifier tablosu (taslaklarda ret sayısı) gösterir.
- Brief "sistem bir sonraki adımı gördüğüne göre seçmeli" diyor: `planner` kaynaklı final cevapların payı ve
  doğruluğu, araçların cevabı fiilen etkileyip etkilemediğinin ölçüsüdür.
- Test bölmesine yalnızca kollar ve N dev'de seçildikten sonra, bir kez dokunulur (önerilen alt küme:
  `baseline agent_free agent_verif_strict`).
