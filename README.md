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
cp .env.example .env    # ANTHROPIC_API_KEY (veya OPENAI_API_KEY) girin. Anahtar asla koda yazılmaz.
```

Veri `data/` altında olmalı: `data/VTC-Bench.tsv`, `data/VTC-Bench_GTToolChain.tsv`, `data/images/...`.

## Config (`config.yaml`)

| Anahtar | Açıklama |
|---|---|
| `llm.provider` | `anthropic` \| `openai` (OpenAI-uyumlu: vLLM, OpenRouter...) \| `mock` |
| `llm.model` | Planner **ve** baseline aynı modeli kullanır (adil karşılaştırma) |
| `llm.anthropic.effort` | `low`…`max`: düşünme derinliği / maliyet |
| `llm.cache_dir` | Aynı istek → diskteki cevap. Tekrar koşular aynı sonucu verir, para harcamaz |
| `llm.log_path` | Her çağrı `logs/calls.jsonl`'a yazılır |
| `pricing` | USD / 1M token; maliyet hesabı buradan |
| `agent.max_steps` | Planner adım sınırı N (varsayılan 6) |
| `agent.tool_timeout_s` | Araç başına süre sınırı |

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

## Çıktılar

```
logs/calls.jsonl                       her LLM çağrısı: zaman, tag, prompt özeti, token, maliyet, gecikme, hata, cached
runs/<run_id>/<item_id>.json           item (gold dahil) + Result + tüm adımlar  → Hafta 5 hata analizi
runs/<run_id>/images/<item_id>/        adımlarda üretilen ara görseller (step_XX.png)
runs/<run_id>/summary.jsonl            item başına tek satır: final, gold, stopped_by, n_calls, cost
runs/<run_id>/config.json              koşunun config anlık görüntüsü
```

Trace'i tekrar yüklemek: `from agent.trace import load_trace; item, result = load_trace("runs/x/ocr_1.json")`.

## Repo yapısı

```
common/    types.py (ortak sözleşme), llm.py (tek LLM sarmalayıcı), dataset.py (TSV → Item),
           images.py, config.py, discovery.py
agent/     planner.py, executor.py, loop.py, trace.py, run.py (CLI), prompts/*.md
tools/     base.py — Kişi B/C araçları buraya (otomatik keşfedilir)
verifiers/ base.py, registry.py — kategori verifier'ları buraya (otomatik keşfedilir)
baseline/  tek seferlik VLM baseline'ı (Kişi B)
eval/      metrikler (doğruluk, maliyet, ablation tabloları)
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

Soru metnini planner ile **aynı** biçimde vermek için `common.dataset.format_question(item)` kullanın (şıklar + "harf ile cevapla"). Demo, `baseline/baseline.py` içinde `answer(item, image, llm) -> str` bulursa onu çağırır; yoksa basit bir tek seferlik çağrı yapar.

## Döngü kuralları (agent/loop.py)

- **Adım** = bir planner kararı (araç çağrısı veya cevap). En fazla `max_steps` adım.
- Son adımda araçlar kapatılır, planner cevap vermeye zorlanır. Böylece `max_steps`'te de bir aday cevap olur.
- Durma: `verified` (verifier onayı) · `planner_stop` (verifier kapalı/yok, ilk cevapta durur) · `max_steps` (son aday döner) · `error` (LLM kalıcı hatası).
- Geçersiz planner çıktısı (bozuk JSON, bilinmeyen araç, hatalı parametre): hata planner'a gösterilip bir kez daha sorulur. Yine geçersizse adım `invalid` sayılır ve döngü devam eder.
- Tekrar tespiti: aynı araç + aynı parametre + **aynı girdi görseli** ikinci kez çalıştırılmaz, planner'a uyarı gider. Verifier'ın reddettiği cevap tekrar gelirse yeniden doğrulanmaz.
- Verifier çökerse cevap kabul edilir (`planner_stop`, adımda `error="verifier_error"`).
- `Result.n_calls` / `cost_usd`: o item'daki tüm LLM çağrıları (planner + JSON retry'ları + aynı süreçte LLM kullanan verifier).
