# Veri

Kaynak [VTC-Bench](https://github.com/zhuzil/VTC-Bench). Bu projede yalnızca OCR, counting ve chart soruları kullanılır. TSV satırları ve diğer kategorilerin görselleri silinmez; `common/dataset.py` yüklerken kimlik önekine göre eler.

## Dosyalar

| Dosya | Ne |
|---|---|
| `VTC-Bench.tsv` | Sorular. Sütunlar: `index`, `id`, `category`, `image`, `question`, `answer`, `A`, `B`, `C`, `D` |
| `VTC-Bench_GTToolChain.tsv` | Referans araç zinciri. Skora girmez; `meta["gt_toolchain"]` içine konur |
| `images/<kategori>/` | Görseller |

Şıklar doluysa `meta["options"] = {"A": "...", ...}` olur ve `answer` harftir. A–D boşsa `options` yoktur; `answer` doğrudan metindir.

## Kullanılan sorular

Toplam 680 satır var. Yükleyici 235 soru bırakır. Görselleri diskte duruyor.

| Kategori | Soru | Cevap |
|---|---:|---|
| OCR | 50 | 49'u serbest metin. Tek şıklı istisna: `ocr_15`, cevap `B` |
| Counting | 85 | 84'ü dört şık, cevap harf, şık metni sayı. `counting_69` cevap olarak `B` yazar ama A–D boş |
| Chart | 100 | Hepsi dört şık, cevap harf. Şıklar çoğu zaman sayı, bazen metin (`5 months`) |

`ocr_15` ve `counting_69` özel diye bir kümeye zorlanmaz.

## Bölme

Eğitim yok. Her kategori kendi içinde, tohum `42`, `%30` dev / `%70` test. Dev sayısı `round(n * 0.3)`: OCR 15/35, counting 26/59, chart 30/70.

Kimlik listeleri `splits/dev.json`, `splits/test.json` ve özet `splits/manifest.json`. Aynı komut aynı listeleri yazar:

```bash
python -m common.splits
```

Okumak:

```python
from common.dataset import load_items
from common.splits import load_split

dev_items = load_items(ids=load_split("dev"))
```
