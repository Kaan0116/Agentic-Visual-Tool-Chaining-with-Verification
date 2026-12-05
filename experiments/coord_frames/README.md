# Deney: araç koordinatları hangi çerçevede olmalı?

**Soru.** Planner, crop/ocr/draw gibi araçlara kutu koordinatı veriyor. Ama
`config.yaml`'daki `max_image_side: 1568` yüzünden 235 görselin 55'i (%23) modele küçültülerek
gidiyor ve model, gördüğü görselden tahmin ettiği koordinatları orijinal boyuta kendisi ölçeklemek
zorunda kalıyor.

`claude-opus-5-5` (Opus 4.7 ve sonrası) 2576 px uzun kenar / 3.75 MP'ye kadar görseli küçültmeden
alıyor; bu sınırda yalnızca 23 görsel (%10) küçülüyor.

## Kollar

| Kol | Gönderilen görsel | Model koordinatı şurada verir |
|---|---|---|
| A (bugünkü) | ≤1568 px | orijinal görselin pikselleri (kendisi ölçekler) |
| B | ≤1568 px | 0–1000 normalize |
| C | ≤1568 px | gördüğü görselin pikselleri, kod ölçekler |
| D | ≤2576 px ve ≤3.75 MP | orijinal görselin pikselleri |

## Görev ve ölçüt

- **Görev:** OCR'ın tam çözünürlükte güvenle okuduğu bir metin satırı modele verilir
  ("Find the text …") ve sıkı bir kutu istenir. Soru cevaplatılmaz: yalnızca yer gösterme
  ölçülür.
- **Hedefler:** `gold_boxes.py` üretir. OCR + chart görsellerinden 203 hedef; 74'ü 1568 px'ten büyük
  22 görselde. Küçük yazılar tercih edilir.
- **Asıl ölçüt, kullanılabilir kırpma:** gold kutunun ≥%90'ı tahminin içinde ve tahmin ≤10×
  gold alanı.
- **İkincil ölçüt, OCR hit:** OCR kendi başına gürültülü (gold kutunun kendisi bile hedeflerin
  ~%20'sinde okunamıyor), bu yüzden yalnızca gold kutusu okunabilen hedeflerde sayılır.
- **Ek:** medyan IoU ve merkez hatası (köşegenin %'si). Küçük görseller (≤1568 px) kontrol grubu:
  orada A, C ve D aynı görseli görür.

## Çalıştırma

```bash
python -m experiments.coord_frames.gold_boxes          # hedefler (OCR önbellekli, ~2 dk ilk sefer)
python -m experiments.coord_frames.run --dry-run       # çağrı sayısı ve maliyet tahmini
python -m experiments.coord_frames.run --provider mock --limit 3   # boru hattı testi, ücretsiz
python -m experiments.coord_frames.run --run-id v1     # gerçek koşu, .env'de ANTHROPIC_API_KEY gerekir
```

### Açık modeller (OpenAI-uyumlu API)

`common/llm.py`'nin `openai` sağlayıcısı OpenRouter, vLLM, Together, Gemini'nin OpenAI-uyumlu API'si
gibi her uç noktayla çalışır. Model adı ve fiyat sağlayıcının sayfasından alınmalı. Aşağıdaki değerler
örnektir.

```bash
python -m experiments.coord_frames.run --provider openai --model <model-adı> \
    --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
    --price-in <USD/1M> --price-out <USD/1M> --d-max-side <modelin sınırı> --run-id qwen_v1
```

Dikkat edilecekler:
- **D kolu** varsayılan olarak Claude'un sınırını (2576 px / 3.75 MP) kullanır. Açık modelde
  `--d-max-side/--d-max-pixels` ile o modelin sınırını verin.
- **Çerçeve kontrolü tablosu** ve **maliyet tahmini** Claude'un token formülünü (~w*h/750) kullanır.
  Açık modellerde yalnızca kaba bir yol göstericidir.
- Açık VLM'ler kendi koordinat alışkanlıklarıyla eğitilmiştir: bazıları 0–1000 normalize kutu
  bekler, bazıları kendi içinde yeniden boyutladığı görselin piksellerini. Bu yüzden kazanan kol
  modele göre değişebilir; deney bunu ölçmek içindir.

Sonuçlar `experiments/coord_frames/runs/<run_id>/` altına yazılır (`results.jsonl`, `summary.md`).
Tüm LLM çağrıları `logs/calls.jsonl`'a loglanır ve `logs/cache` ile önbelleğe alınır; aynı koşuyu
tekrar çalıştırmak ücretsizdir.
