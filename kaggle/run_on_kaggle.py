"""Deneyleri Kaggle GPU notebook'unda (T4 x2 / P100) yerel Qwen + Ollama ile koşar.

Kaggle'da yeni bir notebook açın: Settings -> Accelerator: GPU T4 x2, Internet: On. Tek hücreye:

    !git clone https://github.com/Kaan0116/Agentic-Visual-Tool-Chaining-with-Verification.git /kaggle/working/repo
    %cd /kaggle/working/repo
    !python kaggle/run_on_kaggle.py --job ablation --split dev --tag v1

Ayrıntılar ve iş tanımları: kaggle/README.md.

Betik sırayla: pip bağımlılıkları -> Ollama kurulumu -> `ollama serve` (arka planda) -> modelleri çekme ->
(varsa) önceki oturumun runs/ ve logs/ klasörlerini geri yükleme -> işi koşma -> sonuçları
/kaggle/working/results.zip olarak paketleme. Kaggle oturumu 12 saatte kapanır: --hours sınırına gelince
betik yeni iş başlatmaz, o ana kadarki sonuçları paketler. Aynı komutu sonraki oturumda (önceki
results.zip'i girdi olarak ekleyip) çalıştırmak, biten item'ları atlayarak kaldığı yerden devam eder.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else REPO / "kaggle_out"
MODELS = ["qwen3-vl:8b-instruct", "qwen3:8b"]
T0 = time.time()


def sh(cmd: str, check: bool = True, env=None) -> int:
    print(f"\n$ {cmd}", flush=True)
    rc = subprocess.call(cmd, shell=True, cwd=REPO, env=env)
    if check and rc != 0:
        raise SystemExit(f"komut başarısız ({rc}): {cmd}")
    return rc


def hours_left(limit_h: float) -> float:
    return limit_h - (time.time() - T0) / 3600


# ------------------------------------------------------------------ kurulum
def install_python_deps():
    # Kaggle imajında opencv-python (GUI'li) kurulu: headless ile çakışmasın diye önce kaldır
    sh(f"{sys.executable} -m pip uninstall -y -q opencv-python opencv-contrib-python", check=False)
    sh(f"{sys.executable} -m pip install -q -r requirements.txt")


def ollama_up() -> bool:
    return subprocess.call("curl -s http://127.0.0.1:11434/api/version > /dev/null", shell=True) == 0


def start_ollama():
    """Sunucu zaten çalışıyorsa (aynı oturumda önceki hücre) onu kullanır ve None döner."""
    if ollama_up():
        print("ollama zaten çalışıyor")
        for m in MODELS:
            sh(f"ollama pull {m}", check=False)
        return None
    if not shutil.which("ollama"):
        if not shutil.which("zstd"):  # yeni Ollama kurulum paketi zstd ile sıkıştırılmış; Kaggle imajında yok
            sh("apt-get update -qq && apt-get install -y -qq zstd")
        sh("curl -fsSL https://ollama.com/install.sh | sh")
    env = dict(os.environ)
    env.setdefault("OLLAMA_MAX_LOADED_MODELS", "2")  # planner (VL) + verifier (metin) birlikte bellekte kalsın
    env.setdefault("OLLAMA_KEEP_ALIVE", "-1")
    env.setdefault("OLLAMA_NUM_PARALLEL", "1")
    log = open(WORK / "ollama.log", "a")
    proc = subprocess.Popen(["ollama", "serve"], stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        if ollama_up():
            break
        time.sleep(1)
    else:
        raise SystemExit("ollama serve başlamadı, ollama.log'a bakın")
    sh("ollama --version", check=False)
    for m in MODELS:
        sh(f"ollama pull {m}")
    return proc


def restore_previous(prev: str | None):
    """Önceki oturumun results.zip'i (Kaggle'da 'Add Input' ile eklenmiş) -> runs/ ve logs/ (LLM önbelleği)."""
    cands = [Path(prev)] if prev else sorted(Path("/kaggle/input").glob("**/results.zip"))
    for z in cands:
        if z.exists():
            print(f"önceki sonuçlar geri yükleniyor: {z}")
            with zipfile.ZipFile(z) as f:
                f.extractall(REPO)
            return
    print("önceki sonuç yok (ilk oturum)")


def package_results():
    out = WORK / "results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as f:
        for folder in ("runs", "logs"):
            for p in (REPO / folder).rglob("*"):
                if p.is_file():
                    f.write(p, p.relative_to(REPO))
    print(f"\n-> {out}  ({out.stat().st_size / 1e6:.1f} MB). Notebook'u 'Save Version' ile kaydedin; "
          f"sonraki oturumda bu dosyayı Add Input ile ekleyip aynı komutu çalıştırın.")


# ------------------------------------------------------------------ işler
def job_commands(a) -> list[str]:
    py = sys.executable
    cfg = f"--config {a.config}" if a.config else ""
    sp = f"--split {a.split}"
    steps = " ".join(map(str, a.steps))
    mt = f"--min-tool-calls {a.min_tool_calls}" if a.min_tool_calls is not None else ""
    if a.job == "smoke":
        return [f"{py} -m baseline.run_baseline {cfg} --ids ocr_5 counting_1 chart_1 --run-id kaggle_smoke_baseline",
                f"{py} -m agent.run {cfg} --ids ocr_5 counting_1 chart_1 --run-id kaggle_smoke_agent"]
    if a.job == "baseline":
        return [f"{py} -m baseline.run_baseline {cfg} {sp} --run-id {a.tag}_{a.split}_baseline"]
    from eval.ablation import ARMS
    if a.job == "agent":  # v4: tam sistem (strict kapı) + verifier'sız kol
        n = a.steps[0]
        arms = [x for x in (a.arms or ["agent_verif_strict", "agent_free"]) if x != "baseline"]
        return [f"{py} -m agent.run {cfg} {sp} --max-steps {n} {mt} {' '.join(ARMS[x])} "
                f"--run-id {a.tag}_{a.split}_{x}_n{n}" for x in arms]
    if a.job == "ablation":
        # Büyük N önce: önbellek paylaşımı sayesinde küçük N'ler çoğunlukla önbellekten gelir
        arms = a.arms or ["baseline", *ARMS]
        cmds = [f"{py} -m baseline.run_baseline {cfg} {sp} --run-id {a.tag}_{a.split}_baseline"] \
            if "baseline" in arms else []
        for n in sorted(a.steps, reverse=True):
            for x in arms:
                if x != "baseline":
                    cmds.append(f"{py} -m agent.run {cfg} {sp} --max-steps {n} {mt} {' '.join(ARMS[x])} "
                                f"--run-id {a.tag}_{a.split}_{x}_n{n}")
        return cmds
    raise SystemExit(f"bilinmeyen iş: {a.job}")


def report(a):
    py = sys.executable
    if a.job == "ablation":
        sh(f"{py} -m eval.ablation table --split {a.split} --tag {a.tag}", check=False)
        n = max(a.steps)
    elif a.job == "agent":
        n = a.steps[0]
    else:
        return
    full = f"runs/{a.tag}_{a.split}_agent_verif_strict_n{n}"
    sh(f"{py} -m eval.run_eval {full} --compare runs/{a.tag}_{a.split}_baseline", check=False)
    sh(f"{py} -m eval.toolchain_analysis {full} --csv", check=False)
    sh(f"{py} -m eval.verifier_stats {full}", check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=["smoke", "baseline", "agent", "ablation"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--steps", nargs="+", type=int, default=[6],
                    help="agent: tek N; ablation: N listesi (ör. 2 4 6 8)")
    ap.add_argument("--min-tool-calls", type=int, default=None)
    ap.add_argument("--arms", nargs="+", default=None,
                    help="v4 kolları (eval/ablation.py ARMS); agent işi varsayılanı: agent_verif_strict agent_free")
    ap.add_argument("--config", default=None, help="ör. configs/kaggle.yaml")
    ap.add_argument("--hours", type=float, default=11.0, help="bu süreden sonra yeni komut başlatma")
    ap.add_argument("--prev", default=None, help="önceki results.zip yolu (yoksa /kaggle/input'ta aranır)")
    ap.add_argument("--skip-setup", action="store_true", help="pip kurulumunu atla (Ollama yine de başlatılır)")
    a = ap.parse_args(argv)

    WORK.mkdir(parents=True, exist_ok=True)
    restore_previous(a.prev)
    if not a.skip_setup:
        install_python_deps()
    proc = start_ollama()  # oturumda kendi başlattığımız sunucuyu sonda kapatırız; hazır bulduğumuza dokunmayız
    try:
        for cmd in job_commands(a):
            left = hours_left(a.hours)
            if left <= 0.25:
                print(f"\nSüre sınırı ({a.hours} sa) doldu; kalan komutlar sonraki oturuma: {cmd}")
                break
            # Komut yarıda kesilse de biten item'lar diske yazılmış olur (resume)
            sh(f"timeout {int(left * 3600)} {cmd}", check=False)
            package_results()
        report(a)
    finally:
        package_results()
        if proc:
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
