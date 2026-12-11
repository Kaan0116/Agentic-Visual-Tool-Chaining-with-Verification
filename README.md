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
| `verifiers.text_model` | Verifier'ların yalnız metin çağrıları (varsayılan `qwen3:8b`) |
| `llm.anthropic.effort` | `low`…`max`: düşünme derinliği / maliyet |
| `llm.cache_dir` | Aynı istek → diskteki cevap. Tekrar koşular aynı sonucu verir, para harcamaz |
| `llm.log_path` | Her çağrı `logs/calls.jsonl`'a yazılır |
| `pricing` | USD / 1M token; maliyet hesabı buradan |
| `agent.max_steps` | Planner adım sınırı N (varsayılan 6) |
| `agent.tool_timeout_s` | Araç başına süre sınırı |
| `agent.draft_first` | `true` (v3): önce araçsız bakış (baseline ile aynı çağrı) = taslak; planner taslağı araçlarla kontrol eder |
| `agent.change_policy` | `verifier`: taslaktan farklı cevap yalnızca verifier onaylarsa ya da taslağı reddettiyse geçer, yoksa taslak korunur (`stopped_by=kept_draft`). `free`: planner'ın son cevabı |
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

```bash
# 0) Bütçe: koşmadan önce tahmin (API çağrısı yok)
python -m eval.cost_report --dry-run --mode baseline --split dev
python -m eval.cost_report --dry-run --mode agent --split dev --max-steps 6

# 1) Baseline (tek seferlik VLM, aynı model + aynı sarmalayıcı)
python -m baseline.run_baseline --split dev                      # -> runs/baseline_dev/

# 2) Ajan
python -m agent.run --split dev --run-id agent_dev               # tam sistem
python -m agent.run --split dev --run-id agent_dev_noverif --no-verifier

# 3) Metrikler: kategori doğruluğu + bootstrap %95 CI, ort. adım/çağrı, $/soru; McNemar
python -m eval.run_eval runs/agent_dev --compare runs/baseline_dev

# 4) Ablation: baseline, verifier'sız, tam sistem, N = 2 4 6 8 (önce tahmin basar, --yes ile koşar)
python -m eval.ablation run --split dev --tag v1 --steps 2 4 6 8 --yes
python -m eval.ablation table --split dev --tag v1               # -> runs/ablation_v1_dev.md/.csv

# 5) Hata analizi ve verifier ölçümü
python -m eval.error_analysis runs/v1_dev_full_n6 --baseline runs/v1_dev_baseline   # -> error_analysis.csv (elle etiketle)
python -m eval.error_analysis runs/v1_dev_full_n6 --summarize
python -m eval.verifier_stats runs/v1_dev_full_n6                # doğru/yanlış onay/ret, hata örnekleri
python -m eval.toolchain_analysis runs/v1_dev_full_n6 --csv       # araç seçimi vs VTC-Bench referans zinciri

# 6) Harcanan: logs/calls.jsonl özeti (model ve çağrı türüne göre)
python -m eval.cost_report
```

Final: N ve promptlar dev'de seçildikten sonra aynı komutları `--split test` ile **bir kez** çalıştırın.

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
  aileler, Jaccard'a göre doğruluk).

## Kaggle'da çalıştırma

Yerelde uzun süren koşular (ablation, test) için: `kaggle/README.md`. Kısaca, GPU T4 x2 + Internet açık bir
notebook'ta:

```python
!git clone https://github.com/Kaan0116/Agentic-Visual-Tool-Chaining-with-Verification.git /kaggle/working/repo
%cd /kaggle/working/repo
!python kaggle/run_on_kaggle.py --job ablation --split dev --tag v1 --steps 2 4 6 8 --config configs/kaggle.yaml
```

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
tools/     15 OpenCV/OCR aracı (otomatik keşfedilir; bkz. tools/README.md)
verifiers/ ocr.py, chart.py, counting.py + base.py, registry.py (bkz. verifiers/README.md)
baseline/  baseline.py (tek seferlik VLM), run_baseline.py (CLI), prompts/*.md
eval/      normalize.py, runs.py (koşu okuyucu), metrics.py (doğruluk, CI, McNemar), run_eval.py,
           ablation.py, error_analysis.py, verifier_stats.py, cost_report.py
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
- Durma: `verified` (verifier onayı) · `unverifiable` (verifier "doğrulanamadı" dedi; ret değil, cevap kabul) · `planner_stop` (verifier kapalı/yok, ilk cevapta durur) · `max_steps` (son aday döner) · `error` (LLM kalıcı hatası).
- Geçersiz planner çıktısı (bozuk JSON, bilinmeyen araç, hatalı parametre): hata planner'a gösterilip bir kez daha sorulur. Yine geçersizse adım `invalid` sayılır ve döngü devam eder.
- Tekrar tespiti: aynı araç + aynı parametre + **aynı girdi görseli** ikinci kez çalıştırılmaz, planner'a uyarı gider. Verifier'ın reddettiği cevap tekrar gelirse yeniden doğrulanmaz.
- Verifier çökerse cevap kabul edilir (`planner_stop`, adımda `error="verifier_error"`).
- `Result.n_calls` / `cost_usd`: o item'daki tüm LLM çağrıları (planner + JSON retry'ları + aynı süreçte LLM kullanan verifier).
