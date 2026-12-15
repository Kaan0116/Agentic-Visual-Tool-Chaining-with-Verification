## Kendi görselinle kullanım

Veri setine bağlı olmadan, herhangi bir görsel ve serbest bir soruyla ajanı çalıştırmak için `agent.ask`:

```bash
python -m agent.ask fis.jpg "How much did it cost in total?" --config configs/haiku.yaml
python -m agent.ask foto.jpg "How many birds are in the picture?" --options "A=12,B=15,C=18"
python -m agent.ask grafik.png "What is the value of the red bar?" --category chart
python -m agent.ask foto.jpg "What color is the car?" --json --save-trace runs/ask_demo
python -m agent.ask foto.jpg "What is this?" --provider mock      # API anahtarsız duman testi
```

Çıktı: cevap, seçilen kategori (ve neden), durma nedeni, kısa adım listesi (araç, parametreler, tek satır gözlem,
verifier kararı) ve maliyet/süre. Örnek:

```
Cevap: 137.50 EUR
Kategori: ocr (rule: document-word)
Durum: verified - verifier onayladı | kaynak: draft
Görsel: 1000x700 | EXIF yönü uygulandı (orientation=6)
Adımlar:
   0. taslak           cevap='137.50 EUR'
      -> araçsız ilk bakış
      verifier: ONAY - the verifier's own OCR reads '137.50 EUR' as a whole word in the region ...
Maliyet: $0.0003 | LLM çağrısı: 2 | araç çağrısı: 0 | süre: 4.935 sn | model: anthropic/claude-haiku-5-5
```

### Bayraklar

| bayrak | anlamı |
|---|---|
| `--options "A=..,B=.."` | çoktan seçmeli şıklar (2-4 şık, harfler A-D; `"A: ..; B: .."` ve harfsiz `"3,7,9"` da olur). Cevap şık harfidir |
| `--category auto\|ocr\|counting\|chart\|general` | verifier'ı (ve config'te `agent.tools_by_category` varsa araç setini) seçer. Varsayılan `auto` |
| `--config DOSYA` | config (ör. `configs/haiku.yaml`); verilmezse `config.yaml` (yerel Ollama) |
| `--max-steps N` | planner adım sınırı (config: `agent.max_steps`) |
| `--json` | stdout'a tek bir JSON nesnesi (günlükler stderr'e); hata da JSON: `{"ok": false, "error": {"code", "message"}}` |
| `--save-trace KLASÖR` | `KLASÖR/ask_<id>.json` (tüm adımlar), `KLASÖR/images/` (ara görseller), `KLASÖR/input.png` (yüklenmiş girdi) |
| `--no-verifier` | verifier kapalı |
| `--min-tool-calls K` | cevaptan önce en az K araç çağrısı (config: `agent.min_tool_calls`); `0` basit sorularda bir-iki LLM çağrısı kazandırır |
| `--no-llm-router` | `auto` yönlendirmede LLM çağrısı yapma (kurallar belirsizse `general`) |
| `--provider`, `--model` | config'teki sağlayıcı/modeli ez |

Çıkış kodu: `0` cevap üretildi · `1` çalışma hatası (LLM/kimlik hatası, cevap yok) · `2` girdi hatası.

### Kategori nasıl seçilir (`auto`)

1. **Kurallar** (`agent/ask.py: _RULES`): soru metnindeki sözcüklere puan verilir. Grafik sözcükleri (chart, graph,
   axis, proportion, percentage...) → `chart`; "count ...", "how many ...", "total number" → `counting`; "written",
   "license plate", "receipt", "how much", "who is" ... → `ocr`. En yüksek puan ≥ 2 ve ikinciden fazlaysa karar verilir.
   Birkaç Türkçe anahtar sözcük de var (kaç tane, yazıyor, grafik), ama sorular modele İngilizce sorulursa daha iyi.
2. Kurallar belirsizse **tek bir metin-yalnız LLM çağrısı** (görsel gönderilmez, önbelleklenir, `tag=router`).
3. O da yoksa/başarısızsa **`general`**: verifier yok, tüm araçlar. Yanlış verifier'a gitmektense güvenli taraf.

Dev bölmesinin 71 sorusunda (yalnız soru metni + kategori etiketi): kurallar 61 soruyu doğru kategoriye, 10'unu
`general`'a yönlendirdi, yanlış kategori yok; LLM yedeğiyle (Haiku, tek koşu) 65 doğru, 5 `general`, 1 yanlış
(bir grafik sorusu `ocr`'a). Kurallar bu sorulara bakılarak yazıldı; yeni sorularda oran daha düşük olacaktır.
Emin olduğunuzda `--category` ile kendiniz seçin.

Ne zaman hangisi: görseldeki **yazıyı/sayıyı okumak** → `ocr`; fotoğraftaki **nesneleri saymak** → `counting`;
**grafikten değer okumak/hesaplamak** → `chart`; renk, konum, betimleme gibi her şey → `general`.

### Görsel girdisi

- Biçimler: PNG, JPG, BMP, WEBP, TIFF (GIF'in ilk karesi). PDF, HEIC, SVG, video desteklenmez; açık bir hata verilir.
- Telefon fotoğrafları: EXIF yön etiketi yüklerken uygulanır (dik çekilmiş fotoğraf dik işlenir).
- Gri, alfa kanallı (saydam yerler beyaza bindirilir), 16-bit görseller 8-bit BGR'ye çevrilir.
- Uzun kenarı 4096 pikselden büyük görseller 4096'ya küçültülür (çıktıda not düşülür); 8 pikselden küçükler reddedilir.
- Dosya yok / boş / bozuk / klasör, boş soru, hatalı şık: `HATA: ...` mesajı ve çıkış kodu 2 (LLM çağrısı yapılmaz).

### Cevaba ne kadar güvenilir?

`Durum` satırına bakın: `verified` = bağımsız kontrol (OCR, grafik yeniden hesabı, CV sayımı) cevabı onayladı.
`unverifiable` = verifier bu soruyu kontrol edemedi; cevap modelin kendi okumasıdır. `planner_stop` = verifier yok
(`general` ya da `--no-verifier`). `max_steps` = adım sınırı doldu, son aday döndü. Dev bölmesinde verifier soruların
çoğunda "doğrulanamadı" der; `verified` olmayan cevap yanlış demek değildir, yalnızca ikinci bir kanıt yoktur.

### Python'dan

```python
from agent.ask import ask, InputError
from common.config import load_config

r = ask("foto.jpg", "How many eggs are in the tray?", config=load_config("configs/haiku.yaml"))
print(r.answer, r.route.category, r.result.stopped_by, r.cost_usd)
d = r.to_dict()          # --json ile aynı yapı
```

Verifier'ların LLM çağrıları config'i kendileri okur; CLI dışında farklı bir config kullanırken çağrıyı
`with common.config.runtime_overrides(None, "configs/haiku.yaml"):` içine alın (CLI bunu kendisi yapar).

### Demo

`python -m demo.app` arayüzündeki kategori listesi de `auto` (varsayılan) ve `general` seçeneklerini içerir; seçilen
kategori istatistik satırında görünür.

### Bilinen sınırlar

- Sistem promptu VTC-Bench için yazıldı: görsellerin "kasıtlı bozulmuş" olabileceğini söyler ve modelin "belirlenemez"
  demesini yasaklar. Temiz bir fotoğrafta gereksiz bir araç adımı atılabilir; cevabı görselde olmayan bir soruya da
  bir tahmin döner.
- Cevaplar kısa tutulur (tek sözcük/sayı/şık harfi); uzun betimleme soruları için uygun değildir.
- Şıklar en fazla 4 tane ve A-D harfli olabilir.
- Varsayılan config'te `min_tool_calls: 1`: verifier taslağı onaylamadıysa en az bir araç çağrılır.
