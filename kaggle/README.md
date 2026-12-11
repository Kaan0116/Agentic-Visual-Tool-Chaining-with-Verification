# Kaggle'da çalıştırma

Yerel makinede (4 GB VRAM) dev bölmesi tek konfigürasyonla ~6 saat sürüyor. Kaggle'ın ücretsiz GPU'sunda
(T4 x2, 16 GB) iki model de tamamen GPU'ya ve birlikte belleğe sığar, model yeniden yükleme beklemesi olmaz.

## Önerilen yol: Commit modunda paralel dev koşusu

Etkileşimli oturum tarayıcıda işlem yapılmazsa kapanır ve `/kaggle/working` silinir. Uzun koşular için
notebook'u **Save Version → Save & Run All (Commit)** ile çalıştırın. Notebook yalnızca iki hücre:

```python
!apt-get update -qq && apt-get install -y -qq zstd
!git clone https://github.com/Kaan0116/Agentic-Visual-Tool-Chaining-with-Verification.git /kaggle/working/repo
%cd /kaggle/working/repo
!pip uninstall -y -q opencv-python opencv-contrib-python && pip install -q -r requirements.txt
!curl -fsSL https://ollama.com/install.sh | sh
```

```python
!bash kaggle/run_dev_parallel.sh v2 dev 6
print(open("/kaggle/working/SONUCLAR_v2.md", encoding="utf-8").read())
```

Üç kategori paralel koşar (Ollama 3 paralel istek; planner GPU0'da, verifier'ın metin modeli GPU1'de).
Dev bölmesi: tam sistem ~45-60 dk, verifier'sız kol ve baseline ~20-30 dk. Bittiğinde sürümün **Output**
sekmesinde `results_v2.zip` ve `SONUCLAR_v2.md` olur. Paralel istekler sayısal sonuçları sıralı koşuya göre
çok az değiştirebilir: karşılaştırılan tüm kollar aynı şekilde koşulmalı.

## Kurulum (bir kez)

1. kaggle.com hesabında telefon doğrulaması yapın (GPU ve internet için gerekli).
2. **New Notebook** → sağ panel **Settings**: *Accelerator* = **GPU T4 x2**, *Internet* = **On**.
3. Repo GitHub'da gizliyse: *Add-ons → Secrets* altına `GITHUB_TOKEN` ekleyip clone URL'sine koyun
   (`https://<token>@github.com/...`). Açık repoda gerek yok.

## Çalıştırma

Tek hücre:

```python
!git clone https://github.com/Kaan0116/Agentic-Visual-Tool-Chaining-with-Verification.git /kaggle/working/repo
%cd /kaggle/working/repo
!python kaggle/run_on_kaggle.py --job smoke --config configs/kaggle.yaml       # önce 3 soruluk deneme
```

Deneme çalışınca asıl işler:

| İş | Komut | Ne koşar |
|---|---|---|
| Ablation (dev) | `--job ablation --split dev --tag v1 --steps 2 4 6 8` | baseline + her N için tam sistem ve verifier'sız |
| Tek N (dev/test) | `--job agent --split test --tag final --steps 6` | tam sistem + verifier'sız, N=6 |
| Yalnız baseline | `--job baseline --split test --tag final` | tek seferlik VLM |

Hepsine `--config configs/kaggle.yaml` ekleyin. `--min-tool-calls 1` ajan koşularına aktarılır.

İş bitince tablolar (ablation, baseline karşılaştırması, araç zinciri, verifier istatistikleri) hücre
çıktısına basılır; tüm `runs/` ve `logs/` (LLM önbelleği dahil) `/kaggle/working/results.zip` olur.
Notebook'u **Save Version → Save & Run All (Commit)** ile çalıştırırsanız tarayıcıyı kapatsanız da devam eder
ve `results.zip` sürümün *Output* sekmesinden indirilir.

## 12 saat sınırı ve devam etme

Kaggle oturumu 12 saatte kapanır (haftalık GPU kotası ~30 saat). Betik 11 saatten sonra yeni komut başlatmaz
(`--hours` ile değişir) ve o ana kadar bitenleri paketler. Devam etmek için:

1. Önceki sürümün çıktısını yeni notebook'a **Add Input → Your Work → (notebook) Output** ile ekleyin.
2. Aynı komutu çalıştırın. Betik `/kaggle/input/**/results.zip`'i bulup `runs/` ve `logs/`'u geri yükler;
   biten sorular atlanır, önbellekteki LLM cevapları yeniden kullanılır.

## Süre tahmini ve sıralama

- Ablation'da büyük N önce koşulur. Ara adımlarda prompt "Step i of N" yerine "Step i" dediği için
  (`agent.show_step_budget: false`) N=4 koşusu N=8'in ilk 3 adımını önbellekten alır; yalnız son adım yenidir.
- Verifier'sız kol, tam sistemin ilk cevaba kadarki çağrılarını önbellekten alır.
- Test bölmesine yalnızca final konfigürasyonla, bir kez dokunun.

## Dikkat

- Aynı koşuyu (aynı `--run-id`) yarısı yerelde yarısı Kaggle'da tamamlamayın: GPU ve CPU'da sayısal sonuçlar
  çok az farklı olabilir. Önbellekte olan çağrılar her yerde aynı cevabı verir, yeni çağrılar vermeyebilir.
  Raporda hangi koşunun nerede yapıldığını yazın.
- `configs/kaggle.yaml` yalnızca performans ayarlarını değiştirir; model, prompt, sıcaklık, seed ve görsel
  boyutu `config.yaml` ile aynıdır.
