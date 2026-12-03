# Ajan Çekirdeği: Çalıştırma ve Tasarım Notları (Kişi A)

Kapsam: `common/llm.py`, `agent/` (planner, executor, loop, trace, CLI), `demo/app.py`, testler.
Durum: döngü uçtan uca çalışıyor, 34/34 test geçiyor (mock araç, verifier ve LLM ile). Gerçek API ile henüz koşu yapılmadı.

## 1. Çalıştırma

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                 # ANTHROPIC_API_KEY (veya OPENAI_API_KEY) girin
```

```bash
pytest -q                                          # testler, API anahtarı gerekmez
python -m agent.run --provider mock --limit 2      # anahtarsız deneme, gerçek görsellerle
python -m agent.run --limit 5 --run-id dev_v1      # kategori başına 5 soru
python -m agent.run --no-verifier --run-id abl_noverif   # ablation: verifier kapalı
python -m agent.run --ids ocr_1 chart_3 --max-steps 8
python -m demo.app                                 # http://127.0.0.1:7860
python -m demo.app --mock                          # anahtarsız arayüz denemesi
```

İlk gerçek koşuyu küçük tutun (`--limit 2`), maliyeti `logs/calls.jsonl` dosyasından kontrol edin.

### Çıktılar

| Dosya | İçerik |
|---|---|
| `logs/calls.jsonl` | Her LLM çağrısı: zaman, tag, prompt özeti, token, maliyet, gecikme, hata, önbellekten mi geldiği |
| `runs/<run_id>/<item_id>.json` | Item (gold dahil), Result ve tüm adımlar. Hafta 5 hata analizi bunlardan yapılır |
| `runs/<run_id>/images/<item_id>/step_XX.png` | Adımlarda üretilen ara görseller |
| `runs/<run_id>/summary.jsonl` | Item başına tek satır: final, gold, stopped_by, n_calls, cost |
| `runs/<run_id>/config.json` | Koşunun config anlık görüntüsü |

Trace'i Python'da tekrar yüklemek için: `from agent.trace import load_trace; item, result = load_trace("runs/dev_v1/ocr_1.json")`.

## 2. Tasarım kararları

1. **Veri dönüştürücü** (`common/dataset.py`)
   - Kategori, id önekinden alınır (`ocr_12` → `ocr`). TSV'deki kategori sütununda `perceptual`, `attention` gibi farklı etiketler olduğu için o sütun kullanılmadı.
   - Şıklar `meta["options"]` içinde. Counting ve chart soruları çoktan seçmeli, gold cevap harf (A–D). OCR soruları serbest metin.
   - Referans araç zinciri `meta["gt_toolchain"]` içinde (sadece analiz için).
   - `format_question(item)` soruyu şıklarla birlikte ortak biçimde üretir. **Baseline da bunu kullanmalı**, yoksa planner ile baseline farklı soru metni görür.

2. **Gold cevap gizlenir.** Planner'a ve verifier'a `answer=""` olan bir kopya gider. Sözleşme verifier'a `item`'ı verdiği için sızıntı riski vardı. Bu davranış testte de kontrol ediliyor.

3. **Sözleşmeye yalnızca varsayılanı olan alanlar eklendi.** Mevcut imzaların hiçbiri değişmedi.
   - `Step`: `data` (aracın yapılandırılmış çıktısı), `image_path`, `error`
   - `Result`: `meta` (token sayıları, süre, model...)
   - `stopped_by` için ek değer `"error"`: LLM çağrısı kalıcı olarak başarısız olursa.
   - Tüm sınıflar `common/types.py` içinde; `tools/base.py`, `verifiers/base.py` ve `agent/trace.py` bunları yeniden dışa aktarır.

4. **Bir "adım" = bir planner kararı** (araç çağrısı veya cevap). Son adımda araçlar kapanır ve planner cevap vermek zorunda kalır. Böylece `max_steps` dolduğunda da elde bir aday cevap olur.

5. **Durma kuralları**
   - `verified`: verifier aday cevabı onayladı.
   - `unverifiable`: verifier soruyu kontrol edemedi (`ok=False` + `evidence["unverifiable"]=True`,
     ör. desteklenmeyen grafik türü). Ret sayılmaz; cevap verifier yokmuş gibi kabul edilir.
   - `planner_stop`: verifier kapalı (`--no-verifier`) veya kategori için verifier yok; planner'ın ilk cevabında durur.
   - `max_steps`: adım sınırı doldu, son aday döner.
   - `error`: LLM kalıcı hatası.

6. **Çalışma görseli.** Planner orijinal görselin yanında son araç çıktısını da görür. Aksi halde crop/zoom gibi araçlar VLM'e fayda sağlamazdı. Planner `"source": "original"` ile orijinal görsele dönebilir. Bu, çağrı başına iki görsel demek; `agent.send_working_image` ayarıyla kapatılabilir.

7. **Tekrar tespiti.** Ölçüt araç + parametre + girdi görselinin sürümü. Aynı threshold'u crop'tan sonra tekrar çalıştırmak bu yüzden serbest. Tekrar eden çağrı çalıştırılmaz, planner'a uyarı gider. Verifier'ın reddettiği bir cevap tekrar gelirse yeniden doğrulanmaz.

8. **Geçersiz planner çıktısı** (bozuk JSON, bilinmeyen araç, hatalı parametre): hata planner'a gösterilip bir kez daha sorulur. Yine geçersizse adım `invalid` sayılır ve döngü devam eder. En kötü durumda bir adım 6 LLM çağrısı yapar (JSON için 2 retry × planner için 1 düzeltme denemesi). Hepsi `n_calls` ve `cost_usd` içinde sayılır.

9. **Verifier çökerse** cevap kabul edilir (`planner_stop`, adımda `error="verifier_error"`), döngü kilitlenmez.

10. **Araç süre sınırı thread ile uygulanır.** Python'da thread öldürülemediği için süreyi aşan araç arka planda çalışmaya devam eder (daemon olduğu için programın kapanmasını engellemez). Planner'a `HATA: ... süre sınırını aştı` gözlemi gider.

11. **Maliyet sayımı.** `track_usage()` bir item boyunca süreçteki tüm LLM çağrılarını toplar: planner, JSON retry'ları ve aynı `common/llm.py` sarmalayıcısını kullanan verifier'lar.

12. **Model ve maliyet**
    - Varsayılan: `claude-opus-5-5`, `effort: low`, refusal fallback'i açık.
    - Daha ucuz seçenek: `claude-haiku-5-5` ($0.10 / $0.50 per 1M token). Fiyatlar `config.yaml` içinde.
    - `provider: openai` ile OpenAI-uyumlu uç noktalar (vLLM, OpenRouter...) kullanılabilir.
    - **Planner ve baseline aynı modeli kullanmalı**, yoksa karşılaştırma adil olmaz.

13. **temperature=0 Claude'da uygulanamıyor.** Güncel Claude modelleri ve SDK `temperature`/`seed` parametresini almıyor. Tekrarlanabilirliği disk önbelleği (`logs/cache`) sağlar: aynı istek aynı cevabı döndürür ve ikinci kez ücret ödenmez. `cost_usd` önbellekten gelen çağrılarda da ilk çağrının maliyetini gösterir; yani yöntemin maliyetini ölçer, o koşuda harcanan parayı değil. OpenAI sağlayıcısında `temperature: 0` ve `seed` gönderilir.

## 3. Ekipten beklenenler / açık konular

- **Araçlar (Kişi B/C):** `tools/` şu an boş. Her araç `tools/` altında bir `Tool` alt sınıfı; kayıt otomatik. Örnek ve kurallar `tools/base.py` ve README'de. Kısaca:
  - Görseller BGR uint8 `np.ndarray` (OpenCV).
  - Yeni görsel üreten araç bunu `Observation.image`'a koyar; bir sonraki adımın çalışma görseli olur.
  - Sayı, bbox gibi sonuçlar `Observation.data`'ya; verifier bunları `trace[i].data` ile okur.
  - Parametreler `params_schema`'ya göre doğrulanır (tip, `enum`, `minimum`/`maximum`, zorunlu alanlar).
- **Verifier'lar (Kişi B/C):** `verifiers/` altında `category` alanı `"ocr" | "counting" | "chart"` olan bir `Verifier` alt sınıfı. Gelen `item.answer` boştur. LLM kullanacaksanız `common.llm.LLM` sarmalayıcısını kullanın ki çağrılar sayılsın ve loglansın.
- **Baseline (Kişi B):** Demo, `baseline/baseline.py` içinde `answer(item, image, llm) -> str` fonksiyonu bulursa onu çağırır; yoksa basit bir tek seferlik çağrı yapar. Bu bir öneri, birlikte netleştirelim.
- **`data/` klasörü:** 680 görsel var ve `.gitignore`'a eklenmedi. Repoya girip girmeyeceğine ekip olarak karar verelim.
- **İlk gerçek API koşusu** henüz yapılmadı; Anthropic isteğinin yapısı sahte bir client ile doğrulandı.
