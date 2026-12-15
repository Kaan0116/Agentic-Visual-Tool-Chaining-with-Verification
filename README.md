# Agentic Visual Tool Chaining with Verification

Tek seferlik bir VLM cevabını (baseline), **planner + OpenCV araçları + verifier** döngüsüyle çalışan bir ajanla karşılaştırıyoruz. Verifier'ın katkısını ablation ile ölçüyoruz.
Veri: [VTC-Bench](https://github.com/zhuzil/VTC-Bench) (arXiv 2603.15030). Yalnızca **OCR (50), Counting (85), Chart (100)** soruları kullanılıyor.

```
Görsel + Soru ─► Planner (VLM) ─► Tool Executor ─► Gözlem ─┐
                    ▲                                     │ (bir sonraki adımı gözleme göre seçer)
                    └─────────────────────────────────────┘
                    │ action = "answer"
                    ▼
              Aday cevap ─► Verifier ─► ok ─────────────────► final  (stopped_by="verified")
                    ▲            │
                    └─ red + gerekçe + önerilen cevap (geri bildirim)
              max_steps dolarsa son aday ───────────────────► final  (stopped_by="max_steps")
```

**v4 (şu anki sürüm):** önce araçsız bir taslak alınır (baseline ile aynı çağrı), planner onu araçlarla kontrol
eder; taslaktan farklı bir cevap değişiklik kapısından (`agent.change_policy`) geçer. Araç koordinatları
0–1000 göreli çerçevededir (Qwen3-VL'nin doğal çerçevesi), planner'a kategoriye göre araç seti gösterilir.
Dev sonuçları ve v4 gerekçeleri: [`docs/SONUCLAR_dev.md`](docs/SONUCLAR_dev.md). Claude hattı (v5: bozulma
teşhisi promptu, `free` kapı, `seen` çerçeve): [`docs/SONUCLAR_v5.md`](docs/SONUCLAR_v5.md).

**Kendi görselinle:** `python -m agent.ask foto.jpg "soru"` (kategori otomatik seçilir; benchmark dışı sorular
`general` = tüm araçlar, verifier'sız). Ayrıntı: [`docs/KULLANIM.md`](docs/KULLANIM.md).

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # yalnızca Claude/OpenAI için: API anahtarı. Anahtar asla koda yazılmaz.
```

Veri `data/` altında olmalı: `data/VTC-Bench.tsv`, `data/VTC-Bench_GTToolChain.tsv`, `data/images/...`.

### Yerel modeller (varsayılan): Qwen3-VL-8B + Qwen3-8B, 4-bit, Ollama

| Rol | Model | Nerede |
|---|---|---|
| Planner, baseline, OCR verifier'ın bölge bulması (görsel + metin) | `qwen3-vl:8b-instruct` (Q4_K_M) | `llm.model` |
| Chart verifier hesabı, counting hedef tanımı (yalnız metin) | `qwen3:8b` (Q4_K_M) | `verifiers.text_model` |
| LLM judge (`--judge`) | `qwen3:8b` | `eval.judge.model` |

```bash
# 1) Ollama: https://ollama.com/download  (qwen3-vl güncel bir sürüm ister; eski sürümde "412 requires a newer version")
# 2) Modeller (~6 GB + ~5 GB)
ollama pull qwen3-vl:8b-instruct   # 'qwen3-vl:8b' DEĞİL: o Thinking sürümü, düşünmeyi kapatmıyor
ollama pull qwen3:8b
# 3) Sunucu (Ollama uygulaması açıksa zaten çalışır)
ollama serve
# 4) Deneme
python -m agent.run --ids ocr_5 counting_1 chart_1
```

Notlar:
- Ollama'nın kendi API'si kullanılır (`common/llm.py: OllamaBackend`): `temperature=0`, `seed=42`, `think=false` (Qwen3 düşünme modu kapalı), `num_ctx` ayarlanır. Ollama'nın varsayılan bağlamı (4096) planner promptuna yetmez.
- 4 GB VRAM'li GPU'da (RTX 3050 Ti, 16 GB RAM) model tam sığmaz: `qwen3-vl:8b-instruct` 16k bağlamla 8.2 GB, %18 GPU / %82 CPU. Ölçülen süreler (2026-12-05, 3 soru):
  - baseline: soru başına ~10–15 sn (ilk çağrı model yüklemesiyle ~40 sn)
  - planner adımı: ~25–65 sn (adım başına ~6–8k token girdi)
  - ajan: soru başına ~2.5–8 dk; dev bölmesi (71 soru) tek konfigürasyonla **~6 saat**
- İki model RAM'e birlikte sığmıyor: verifier'ın metin çağrısı `qwen3:8b`'yi yüklüyor (~15–40 sn), sonraki planner adımı `qwen3-vl`'yi yeniden yüklüyor. Soru başına birkaç on saniye ekler.
- Verifier'sız ablation kolu, tam sistemden SONRA koşulursa planner çağrıları disk önbelleğinden gelir (ilk cevaba kadarki istekler aynı): neredeyse bedava.
- İki model sırayla kullanılır (planner → verifier metin çağrısı). RAM yetmezse Ollama her geçişte modeli yeniden yükler ve koşu çok yavaşlar. `ollama ps` ile ikisinin birlikte yüklü kaldığını kontrol edin. Kalmıyorsa `verifiers.text_model: null` ve `eval.judge.model: qwen3-vl:8b` ile her şey tek modelde çalışır.
- Yerel modelin maliyeti 0'dır. Tablolarda `$/soru` 0 görünür; süre `Result.meta.elapsed_s` alanında.
- Claude ile çalıştırmak için: `--config configs/claude.yaml` (ya da `VTC_CONFIG=configs/claude.yaml`). Bu dosya `extends: ../config.yaml` ile yalnızca farkları yazar.

## Config (`config.yaml`)

| Anahtar | Açıklama |
|---|---|
| `llm.provider` | `ollama` (varsayılan, yerel Qwen) \| `anthropic` \| `openai` (OpenAI-uyumlu: vLLM, OpenRouter...) \| `mock` |
| `llm.model` | Planner **ve** baseline aynı modeli kullanır (adil karşılaştırma). Varsayılan `qwen3-vl:8b-instruct` |
| `llm.ollama` | `num_ctx`, `think`, `keep_alive`, `num_gpu`; `models:` altında model bazında ayar |
| `llm.ollama.json_mode` | `true` (v4): JSON beklenen çağrılarda (planner, verifier'lar, baseline/taslak) Ollama'ya `format: "json"`. Önbellek anahtarına yalnızca açıkken girer |
| `llm.ollama.ctx_warn_frac` | İstem `num_ctx`'in bu oranını (0.95) aşarsa uyarı + `logs/calls.jsonl`'da `ctx_near_limit`; `eval.cost_report` sayar (Ollama sığmayan istemi baştan sessizce kırpar) |
| `llm.ollama.deterministic` | `true`: Kaggle betiği `OLLAMA_NUM_PARALLEL=1` ile koşar (yavaş, tekrarlanabilir). `false` (varsayılan): 3 paralel istek |
| `verifiers.text_model` | Verifier'ların yalnız metin çağrıları (varsayılan `qwen3:8b`) |
| `verifiers.coord_frame` | OCR verifier'ının LLM'den bölge isteme çerçevesi; `null` = `agent.coord_frame` |
| `verifiers.second_look` | `false` (varsayılan). `true`: bağımsız kontrol "doğrulanamadı" derse aynı VLM'e aday cevabı göstermeden 2 okuma (`verifiers/second_look.py`). **Bağımsız değil**; ayrı ablation kolu |
| `llm.anthropic.effort` | `low`…`max`: düşünme derinliği / maliyet |
| `llm.cache_dir` | Aynı istek → diskteki cevap. Tekrar koşular aynı sonucu verir, para harcamaz |
| `llm.log_path` | Her çağrı `logs/calls.jsonl`'a yazılır |
| `pricing` | USD / 1M token; maliyet hesabı buradan |
| `agent.max_steps` | Planner adım sınırı N (varsayılan 6) |
| `agent.coord_frame` | `norm1000` (v4 varsayılanı): araç koordinatları aracın çalıştığı görsele göre 0–1000 göreli; executor piksele çevirir, gözlemler aynı çerçevede yazılır (`tools/_frame.py`). `pixel`: v3. `seen` (v5, `configs/claude.yaml`): modelin gördüğü (llm.max_image_side'a küçültülmüş) görselin pikseli, executor ölçekler; küçültülmeyen görselde `pixel` ile aynı |
| `agent.tools_by_category` | Kategoriye göre planner'a gösterilen araçlar (OCR 7, chart 7, counting 9); `null` = 15 aracın hepsi |
| `agent.verify_draft_stop` | `true` (varsayılan): verifier taslağı onaylarsa araçsız durulur. `false`: yine en az `min_tool_calls` araçla kontrol edilir |
| `agent.tool_timeout_s` | Araç başına süre sınırı |
| `agent.draft_first` | `true` (v3): önce araçsız bakış (baseline ile aynı çağrı) = taslak; planner taslağı araçlarla kontrol eder |
| `agent.change_policy` | `strict` (varsayılan; eski adı `verifier`): taslaktan farklı cevap yalnızca verifier onu onaylarsa ya da taslağı reddettiyse geçer, yoksa taslak korunur (`stopped_by=kept_draft`). `veto`: farklı cevap geçer, yalnızca verifier onu açıkça reddederse taslak korunur. `free`: kapı yok. CLI: `--change-policy` |
| `agent.min_tool_calls` | >0: planner bu kadar başarılı araç çağrısı yapmadan cevap veremez (son adım hariç). CLI: `--min-tool-calls` |
| `agent.show_step_budget` | `false` (varsayılan): ara adımlarda "Step i", son adımda "Step N of N". Farklı N'li koşular önbelleği paylaşır |

Başka bir config için: `--config my.yaml` veya `VTC_CONFIG=my.yaml`.

> **temperature=0 / seed hakkında:** güncel Claude modelleri `temperature`/`seed` parametresini kabul etmiyor. `openai` sağlayıcısında `temperature: 0` ve `seed` gönderilir. Her iki sağlayıcıda da tekrarlanabilirliği disk önbelleği (`cache_dir`) sağlar.

## Çalıştırma

```bash
# Birim + uçtan uca testler (mock araç/verifier/LLM, API anahtarı gerekmez)
pytest -q

# API anahtarı olmadan duman testi (gerçek görseller, mock LLM)
python -m agent.run --provider mock --limit 2

# Ajan: kategori başına 5 soru
python -m agent.run --limit 5 --run-id dev_v1

# Belirli sorular / kategori / adım sınırı
python -m agent.run --ids ocr_1 chart_3 counting_10
python -m agent.run --categories ocr --max-steps 8

# Ablation: verifier kapalı (planner'ın ilk cevabında durur)
python -m agent.run --no-verifier --run-id abl_noverif

# Demo (Gradio): http://127.0.0.1:7860
python -m demo.app            # config.yaml'daki model
python -m demo.app --mock     # API anahtarsız arayüz denemesi
```

### Deney akışı (dev → test)

Dev bölmesi (71 soru) prompt ve N ayarı içindir. Test bölmesine (164 soru) yalnızca final değerlendirmede dokunun.
Her koşu aynı `--run-id` ile tekrar başlatılırsa biten item'ları atlar. API'siz denemek için komutlara `--provider mock` ekleyin.

**Ablation kolları (v4).** Kollar aynı oturumda, aynı N ile koşulur ve ortak item'lar üzerinden eşleştirilerek
karşılaştırılır. v3'teki "tam sistem − verifier'sız" farkı verifier'ın değil kapının etkisini ölçüyordu (kapı
yalnızca verifier açıkken çalışır); kollar bu yüzden ayrıldı:

| Kol | Bayraklar (`agent.run`) | Komşu kolla karşılaştırma neyi ölçer |
|---|---|---|
| `baseline` | — (tek seferlik VLM) | |
| `agent_free` | `--no-verifier --change-policy free` | araçlar + taslak (baseline'a karşı) |
| `agent_verif_free` | `--change-policy free` | verifier geri bildirimi (`agent_free`'ye karşı) |
| `agent_verif_strict` | `--change-policy strict` | strict kapı (`agent_verif_free`'ye karşı); v3 varsayılanı |
| `agent_verif_veto` | `--change-policy veto` | veto kapı (`agent_verif_free`'ye karşı) |
| `agent_verif2_strict` | `--change-policy strict --second-look` | second look (`agent_verif_strict`'e karşı) |

```bash
# 0) Bütçe / süre tahmini (çağrı yok)
python -m eval.cost_report --dry-run --mode agent --split dev --max-steps 6

# 1) Tüm kollar (önce tahmin basar, --yes ile koşar); kol seçimi: --arms
python -m eval.ablation run --split dev --tag v4 --steps 6 --yes
python -m eval.ablation run --split dev --tag v4 --steps 6 --arms baseline agent_free agent_verif_strict --yes

# 2) Tablo: doğruluk + CI, McNemar (baseline'a karşı), final cevabın kaynağı, komşu kol farkları,
#    kapının geri aldığı cevapların karşı-olgusal sayımı (taslak doğru / planner doğru / ikisi de yanlış)
python -m eval.ablation table --split dev --tag v4               # -> runs/ablation_v4_dev.md/.csv
python -m eval.ablation table --split dev --tag v4 --judge       # + LLM judge (VTC-Bench yöntemi)

# 3) Tek koşu: kategori tablosu, final_from dağılımı (her kaynağın doğruluğu), araçsız cevap oranı
python -m eval.run_eval runs/v4_dev_agent_verif_strict_n6 --compare runs/v4_dev_baseline --judge   # VTC-Bench puanlaması

# 4) Hata analizi, verifier ölçümü (taslak kararları ve second look ayrı raporlanır), araç zinciri
python -m eval.error_analysis runs/v4_dev_agent_verif_strict_n6 --baseline runs/v4_dev_baseline
python -m eval.verifier_stats runs/v4_dev_agent_verif_strict_n6
python -m eval.toolchain_analysis runs/v4_dev_agent_verif_strict_n6 --csv   # izin dışı aileler eksik sayılmaz

# 5) Ölçüm gürültüsü: baseline'ı önbelleksiz tekrar koş, soru bazında cevap değişimini ölç
python -m baseline.run_baseline --split dev --run-id v4_dev_baseline_r2 --no-cache
python -m eval.noise runs/v4_dev_baseline runs/v4_dev_baseline_r2

# 6) Harcanan çağrılar ve bağlam sınırına yaklaşan istemler (ctx_near_limit)
python -m eval.cost_report
```

Final: N, kollar ve promptlar dev'de seçildikten sonra `--split test` ile **bir kez** çalıştırın. Bütçe için
test bölmesinde önerilen alt küme: `baseline agent_free agent_verif_strict` (+ dev'de anlamlı çıkarsa
`agent_verif_veto`). Ayrıntı ve süreler: "Kaggle'da çalıştırma".

**Verifier ölçümü bu kurulumla** (gold / yanlış aday; varsayılan yalnızca dev bölmesi, eşikler test'e dokunmasın):

```bash
python -m experiments.verifier_check.ocr_gold_check --config configs/kaggle.yaml --split dev
python -m experiments.verifier_check.chart_gold_check --config configs/kaggle.yaml --split dev
python -m experiments.verifier_check.counting_gold_check --config configs/kaggle.yaml --split dev
# aynıları --second-look ile (aynı VLM'le iki okuma; bağımsız değil)
```

**Koordinat deneyi Qwen ile** (B kolu = `norm1000`): `python -m experiments.coord_frames.run --config configs/kaggle.yaml
--provider ollama --model qwen3-vl:8b-instruct --max-side 1024 --arms A B C --workers 1 --run-id qwen_v1`

Notlar:
- Doğruluk `eval/normalize.py: answers_match` ile hesaplanır: şıklı sorularda harf, diğerlerinde normalize metin/sayı. Eval betiklerine `--judge` verilirse kuralın yanlış dediği cevaplar LLM judge'a da sorulur (`eval/judge.py`, VTC-Bench'in yöntemi): şıklı sorularda cevaptan şık çıkarılır ("There are 4 faces" -> C), serbest metinde (OCR) "aynı cevap mı?" sorulur. Judge yalnızca yanlıştan doğruya çevirebilir; tablolarda katı (yalnız kural) doğruluk ayrı sütunda kalır, çevrilenler `judge_flips.csv`'ye yazılır. Model: `config.yaml -> eval.judge.model`.
- `Result.cost_usd` önbellekten gelen çağrıları da sayar. Yöntemin soru başı maliyeti budur; gerçek harcamayı `eval.cost_report` gösterir.
- Baseline'ın adilliği: soru metni (`format_question`), cevap biçimi kuralı, model ve `effort` ajanla aynıdır. Planner her adımda kısa bir `thought` yazdığı için baseline da cevaptan önce kısa gerekçe yazar (`config.yaml → baseline.reasoning`).
- `--provider` / `--model` CLI ayarı verifier'ların LLM çağrılarına da uygulanır (`common.config.runtime_overrides`).

### Raporlanan ek ölçüler

- **şans tabanı**: rastgele şık seçiminin doğruluğu. Chart'ın tamamı, Counting'in 84/85'i 4 şıklı (%25); OCR
  serbest metin (%0). Doğruluk bu tabana göre yorumlanmalı.
- **araçsız cevap**: hiç hatasız araç çağrısı yapmadan verilen cevapların oranı. Brief "en az iki akıl
  yürütme/eylem adımı" istiyor; bu oran yüksekse ajan fiilen tek seferlik VLM gibi davranıyor demektir.
  Tam sistemde her cevaptan sonra verifier çalışır; verifier'sız kolda bu oran özellikle önemli.
  Gerekirse `--min-tool-calls 1` ile ayrı bir kol koşun.
- **alt gruplar**: OCR, Çince/Japonca/Korece karakterli sorular (`ocr_cjk`, 7/50) ve diğerleri (`ocr_latin`)
  diye ayrı raporlanır (`eval.run_eval` çıktısı).
- **araç zinciri** (`eval.toolchain_analysis`): ajanın araçları ile `VTC-Bench_GTToolChain.tsv`'deki referans
  zincir ortak "araç ailesi" sözlüğüne çevrilip karşılaştırılır (recall / precision / Jaccard, en sık eksik
  aileler, Jaccard'a göre doğruluk). Kategoriye göre araç setiyle ulaşılamayan aileler "izin dışı" diye ayrı sayılır.
- **final cevabın kaynağı** (`meta.final_from`): `draft` (araçsız taslak korundu), `planner` (planner'ın cevabı),
  `kept_draft` (kapı planner'ın cevabını geri aldı), `draft_fallback` (geçerli cevap yok). Brief "sistem bir
  sonraki adımı gördüğüne göre seçmeli" diyor: `planner` payı ve doğruluğu, araçların cevabı fiilen etkileyip
  etkilemediğini gösterir.
- **ölçüm gürültüsü** (`eval.noise`): v3'te aynı ayarla iki baseline koşusu 71 sorunun 14'ünde farklı cevap
  verdi. Kollar arasındaki bundan küçük farklar gürültü olabilir; karşılaştırmalar yalnızca aynı oturumdaki
  kollar arasında anlamlıdır.

## Kaggle'da çalıştırma

Yerelde uzun süren koşular (ablation, test) için: `kaggle/README.md`. Önerilen yol, notebook'u
**Save & Run All (Commit)** ile çalıştırmak (GPU T4 x2 + Internet açık):

```python
!apt-get update -qq && apt-get install -y -qq zstd
!git clone https://github.com/Kaan0116/Agentic-Visual-Tool-Chaining-with-Verification.git /kaggle/working/repo
%cd /kaggle/working/repo
!pip uninstall -y -q opencv-python opencv-contrib-python && pip install -q -r requirements.txt
!curl -fsSL https://ollama.com/install.sh | sh
!bash kaggle/run_dev_parallel.sh v4 dev 6                                   # tüm kollar, dev
# !REPEAT=2 bash kaggle/run_dev_parallel.sh v4 dev 6                        # + baseline tekrarı (gürültü)
# !ARMS="baseline agent_free agent_verif_strict" bash kaggle/run_dev_parallel.sh final test 6   # test
```

Çıktılar: `/kaggle/working/SONUCLAR_<TAG>.md` (ablation, final_from, kapı karşı-olgusalı, verifier, araç zinciri,
gürültü, bağlam özeti, judge'lı tablo) ve `results_<TAG>.zip` (runs + logs).

**Tahmini süreler** (T4 x2, 3 paralel istek; v3 dev koşularından ölçeklenmiş kaba değerler, kesin değil):

| | dev (71 soru) | test (164 soru) |
|---|---|---|
| `baseline` | ~10 dk | ~25 dk |
| `agent_free` | ~20–30 dk | ~50–70 dk |
| `agent_verif_free` / `_strict` / `_veto` (her biri) | ~45–60 dk | ~1.7–2.3 sa |
| `agent_verif2_strict` (second look: +3 çağrı/doğrulanamadı) | ~60–80 dk | ~2.3–3 sa |
| **Tüm kollar** | **~4–5 sa** | ~10–12 sa (Kaggle oturum sınırı 12 sa: alt küme önerilir) |
| Önerilen test alt kümesi (`baseline agent_free agent_verif_strict`) | | **~3–4 sa** |

`DETERMINISTIC=1` (ya da `llm.ollama.deterministic: true`) istekleri sıraya koyar: kabaca 2–3 kat daha yavaş,
ama aynı ayarla tekrarlanan koşular aynı cevabı verir. Paralel mod hızlıdır ama v3'te iki baseline koşusu 71
sorunun 14'ünde farklı cevap verdi; bu modda yalnızca aynı oturumdaki kolları karşılaştırın ve `REPEAT=2` ile
gürültüyü ölçün.

## Veri ve lisans

VTC-Bench: [GitHub](https://github.com/zhuzil/VTC-Bench), [Hugging Face](https://huggingface.co/datasets/zzzhu/VTC-Bench),
arXiv 2603.15030. GitHub reposunda LICENSE dosyası görünmüyor. **Rapor öncesi yapılacak:** Hugging Face dataset
kartındaki lisansı ve görsellerin kaynağını kontrol edip rapora yazın. Veri seti yalnızca değerlendirme için
kullanılıyor; model eğitilmiyor.

## Çıktılar

```
logs/calls.jsonl                       her LLM çağrısı: zaman, tag, prompt özeti, token, maliyet, gecikme, hata, cached
runs/<run_id>/<item_id>.json           item (gold dahil) + Result + tüm adımlar  → Hafta 5 hata analizi
runs/<run_id>/images/<item_id>/        adımlarda üretilen ara görseller (step_XX.png)
runs/<run_id>/summary.jsonl            item başına tek satır: final, gold, stopped_by, n_calls, cost
runs/<run_id>/config.json              koşunun config anlık görüntüsü
runs/<run_id>/results.csv              (baseline) item başına cevap, gold, doğru mu
runs/<run_id>/metrics.csv              eval.run_eval tablosu; compare_<diğer>.csv karşılaştırma
runs/<run_id>/error_analysis.csv       elle etiketlenecek yanlışlar (hata_tipi, not)
runs/<run_id>/verifier_stats.md        verifier karar tablosu + verifier_errors.csv
runs/ablation_<tag>_<split>.md/.csv    ablation tablosu
```

Trace'i tekrar yüklemek: `from agent.trace import load_trace; item, result = load_trace("runs/x/ocr_1.json")`.

## Repo yapısı

```
common/    types.py (ortak sözleşme), llm.py (tek LLM sarmalayıcı), dataset.py (TSV → Item),
           splits.py (dev/test + select_items), images.py, config.py, discovery.py
data/      VTC-Bench TSV'leri, görseller, splits/*.json (bkz. data/README.md)
agent/     planner.py, executor.py, loop.py, trace.py, run.py (CLI), prompts/*.md
tools/     15 OpenCV/OCR aracı (otomatik keşfedilir; bkz. tools/README.md); _frame.py (koordinat çerçevesi)
verifiers/ ocr.py, chart.py, counting.py, second_look.py + base.py, locate.py, registry.py (bkz. verifiers/README.md)
baseline/  baseline.py (tek seferlik VLM), run_baseline.py (CLI), prompts/*.md
eval/      normalize.py, runs.py (koşu okuyucu), metrics.py (doğruluk, CI, McNemar), run_eval.py,
           ablation.py, error_analysis.py, verifier_stats.py, cost_report.py, noise.py, toolchain_analysis.py
experiments/ coord_frames (koordinat deneyi), verifier_check (verifier'ların gold/yanlış aday ölçümü)
demo/      app.py (Gradio)
tests/     pytest; mocks.py sahte araç/verifier/LLM içerir
```

## Ekip için arayüz notları

**Araç eklemek** — `tools/` altında herhangi bir modülde `Tool` alt sınıfı yazmak yeterli, kayıt otomatik:

```python
from tools.base import Tool, Observation

class Flip(Tool):
    name = "flip"
    description = "Flip the image. mode: horizontal | vertical."
    params_schema = {"type": "object",
                     "properties": {"mode": {"type": "string", "enum": ["horizontal", "vertical"]}},
                     "required": ["mode"]}
    def run(self, image, mode):
        import cv2
        return Observation(text=f"flipped {mode}", image=cv2.flip(image, 1 if mode == "horizontal" else 0))
```

- Görseller **BGR uint8** `np.ndarray` (OpenCV). Girdi görseli kopya olarak verilir.
- `Observation.image` doluysa o görsel bir sonraki adımın **çalışma görseli** olur (crop → threshold zincirleme). Planner orijinal görselin yanında çalışma görselini de görür; `"source": "original"` ile orijinale dönebilir.
- `Observation.data` yapılandırılmış sonuçtur (sayı, bbox...). Planner'a özetlenir, verifier `trace[i].data` ile okur.
- Parametreler `params_schema`'ya göre doğrulanır (tip, `enum`, `minimum`/`maximum`, zorunlu alanlar). Hata planner'a geri bildirilir.
- Araç hata fırlatırsa veya süre sınırını aşarsa `Observation(text="HATA: ...")` döner, döngü devam eder.

**Verifier eklemek** — `verifiers/` altında `Verifier` alt sınıfı, `category = "ocr" | "counting" | "chart"`. Verifier'a gelen `item.answer` **boştur** (gold sızmasın diye). Elle kayıt: `verifiers.registry.register(MyVerifier())`.

**LLM sarmalayıcı (baseline ve LLM'li verifier'lar için)**

```python
from common.llm import LLM, track_usage
llm = LLM()                                        # config.yaml
r = llm.chat("Question?", images=[img_bgr], tag="baseline:ocr_1")    # r.text, r.cost_usd, ...
obj, r = llm.chat_json("Return JSON ...", images=[img_bgr])          # bozuk JSON'da 2 kez yeniden sorar
with track_usage() as u: ...                       # u.n_calls, u.cost_usd: bloktaki tüm çağrılar
```

Soru metnini planner ile **aynı** biçimde vermek için `common.dataset.format_question(item)` kullanın (şıklar + "harf ile cevapla"). Demo, baseline cevabı için `baseline.baseline.answer(item, image, llm) -> str` fonksiyonunu çağırır.

## Döngü kuralları (agent/loop.py)

- **Adım** = bir planner kararı (araç çağrısı veya cevap). En fazla `max_steps` adım.
- Son adımda araçlar kapatılır, planner cevap vermeye zorlanır. Böylece `max_steps`'te de bir aday cevap olur.
- Durma: `verified` (verifier onayı) · `unverifiable` (verifier "doğrulanamadı" dedi; ret değil, cevap kabul) · `planner_stop` (verifier kapalı/yok, ilk cevapta durur) · `max_steps` (son aday döner) · `kept_draft` (kapı taslağı geri getirdi) · `error` (LLM kalıcı hatası).
- **Taslak** (`agent.draft_first`): döngüden önce araçsız bir bakış (baseline ile aynı çağrı) verifier'a gider. Onaylanırsa `verify_draft_stop=true` iken araçsız durulur; `false` iken planner yine araçla kontrol eder ve onaylı cevabı tekrar söylerse yeniden doğrulanmadan durur.
- **Değişiklik kapısı** (`agent.change_policy`, yalnızca verifier açıkken ve taslak varken): `strict` taslaktan farklı cevabı ancak verifier onu onaylarsa (ya da taslağı reddettiyse) geçirir; `veto` farklı cevabı geçirir, yalnızca verifier onu açıkça reddederse (ya da onaylı taslaktan onaysız cevaba geçilirse) taslağı geri getirir; `free` kapı yok. Taslak reddedildiyse hiçbir politika onu geri getirmez. Geri alınan cevap `meta.planner_final`'da durur.
- **Emek yönlendirme** (`agent.effort_routing`, varsayılan kapalı; `agent/confidence.py`): taslağın güveni `meta.confidence`'a yazılır (oy birliği, verifier, second look). Açıkken `high` erken durur, `low` daha derin döngüye girer (istenirse `agent.escalation_model` ile). dev'de doğruluğu artırmadı, güven etiketi ise ayırt edici.
- **Koordinatlar** (`agent.coord_frame`): `norm1000`'de planner 0–1000 göreli koordinat verir; executor araç şemasındaki `frame` işaretlerine göre (`x`/`y`/`len`; `draw.positions` için `shape`'e bağlı) piksele çevirir ve `data["_params_px"]`'e yazar. Araçlar gözlem metnini aynı çerçevede üretir; planner'a verinin çerçevedeki kopyası (`data["view_norm1000"]`) gösterilir, ham pikseller verifier'lar için aynen kalır. Alanlar (`min_area`, `area`) her iki çerçevede de pikseldir. "Kırpılmış görselde orijinal koordinat" düzeltmesi (`_box_frame_fix`) yalnızca `pixel` modunda çalışır.
- **Araç seti** (`agent.tools_by_category`): planner yalnızca kategorisinin araçlarını görür; izinsiz araç "bilinmeyen araç" hatasıdır.
- Geçersiz planner çıktısı (bozuk JSON, bilinmeyen araç, hatalı parametre): hata planner'a gösterilip bir kez daha sorulur. Yine geçersizse adım `invalid` sayılır ve döngü devam eder.
- Tekrar tespiti: aynı araç + aynı parametre + **aynı girdi görseli** ikinci kez çalıştırılmaz, planner'a uyarı gider. Verifier'ın reddettiği cevap tekrar gelirse yeniden doğrulanmaz.
- Verifier çökerse cevap kabul edilir (`planner_stop`, adımda `error="verifier_error"`).
- `Result.n_calls` / `cost_usd`: o item'daki tüm LLM çağrıları (planner + JSON retry'ları + aynı süreçte LLM kullanan verifier).
