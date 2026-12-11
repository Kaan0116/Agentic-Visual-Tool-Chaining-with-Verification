#!/usr/bin/env bash
# Kaggle (GPU T4 x2) üzerinde dev bölmesini koşar: tam sistem, verifier'sız kol ve baseline; sonra tablolar.
# Notebook'u "Save & Run All (Commit)" ile çalıştırın: tarayıcı kapalıyken de sürer, çıktılar saklanır.
#
#   bash kaggle/run_dev_parallel.sh [TAG] [SPLIT] [MAX_STEPS]      ör.  bash kaggle/run_dev_parallel.sh v2 dev 6
#
# Çıktılar (/kaggle/working): results_<TAG>.zip (runs + logs, her aşamadan sonra güncellenir),
# SONUCLAR_<TAG>.md (tablolar), log_*.txt, ollama.log
set -u
TAG="${1:-v2}"; SPLIT="${2:-dev}"; N="${3:-6}"
EXTRA="${EXTRA:-}"   # yalnızca deneme için: EXTRA="--provider mock --limit 1" bash kaggle/run_dev_parallel.sh t dev 2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-/kaggle/working}"
mkdir -p "$OUT"; cd "$REPO"

# Ollama: 3 paralel istek, iki model aynı anda bellekte (planner GPU0, metin modeli GPU1)
pkill -f "ollama serve" 2>/dev/null; sleep 3
OLLAMA_NUM_PARALLEL=3 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=-1 nohup ollama serve > "$OUT/ollama.log" 2>&1 &
disown  # iş listesinden çıkar: aşağıdaki bekleme döngüleri yalnızca ajan işlemlerini beklesin
for i in $(seq 1 60); do curl -s http://127.0.0.1:11434/api/version > /dev/null && break; sleep 1; done
ollama pull qwen3-vl:8b-instruct > /dev/null 2>&1
ollama pull qwen3:8b > /dev/null 2>&1
echo "[$(date +%T)] modeller hazır"

pack () {  # zip aracına bağımlı olmadan (python zipfile); runs/logs yoksa sessizce geç
  python - "$OUT/results_${TAG}.zip" <<'PYZ' || true
import os, sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("runs", "logs"):
        for root, _, files in os.walk(top):
            for f in files:
                z.write(os.path.join(root, f))
PYZ
  echo "[$(date +%T)] paketlendi: $1"
}
count () { grep -hE "^(✓|✗)" "$OUT"/log_"$1"_*.txt 2>/dev/null | wc -l; }

par () {  # $1 = run-id, sonrası agent.run'a ek argümanlar; 3 kategori paralel
  local rid="$1"; shift
  local pids=()
  for c in ocr counting chart; do
    python -m agent.run --config configs/kaggle.yaml --split "$SPLIT" --categories "$c" --run-id "$rid" $EXTRA "$@" \
      > "$OUT/log_${rid}_${c}.txt" 2>&1 &
    pids+=("$!")
  done
  # Yalnızca bu üç işlemi bekle (ollama serve gibi başka arka plan işleri sayılmaz)
  while :; do
    sleep 60
    local alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
    echo "[$(date +%T)] $rid: $(count "$rid") soru bitti ($alive işlem çalışıyor)"
    [ "$alive" -eq 0 ] && break
  done
  wait "${pids[@]}" 2>/dev/null
  echo "[$(date +%T)] $rid tamam: $(count "$rid") soru"
}

FULL="${TAG}_${SPLIT}_full_n${N}"; NOV="${TAG}_${SPLIT}_noverif_n${N}"; BASE="${TAG}_${SPLIT}_baseline"
par "$FULL" --max-steps "$N";               pack "$FULL"
par "$NOV"  --max-steps "$N" --no-verifier; pack "$NOV"
python -m baseline.run_baseline --config configs/kaggle.yaml --split "$SPLIT" --run-id "$BASE" $EXTRA > "$OUT/log_${BASE}.txt" 2>&1
pack "$BASE"

# Hatalı (LLM erişilemedi) biten item'lar varsa bir tur daha: resume yalnızca onları koşar
if grep -lq '"stopped_by": "error"' runs/"$FULL"/*.json runs/"$NOV"/*.json runs/"$BASE"/*.json 2>/dev/null; then
  echo "[$(date +%T)] hatalı item'lar yeniden deneniyor"
  par "$FULL" --max-steps "$N"; par "$NOV" --max-steps "$N" --no-verifier
  python -m baseline.run_baseline --config configs/kaggle.yaml --split "$SPLIT" --run-id "$BASE" $EXTRA >> "$OUT/log_${BASE}.txt" 2>&1
fi

{
  echo "# Sonuçlar: $TAG / $SPLIT / N=$N  ($(date))"; echo
  python -m eval.run_eval "runs/$FULL" --compare "runs/$BASE"; echo
  python -m eval.run_eval "runs/$FULL" --compare "runs/$NOV"; echo
  python -m eval.run_eval "runs/$BASE"; echo
  python -m eval.verifier_stats "runs/$FULL"; echo
  python -m eval.toolchain_analysis "runs/$FULL" --csv; echo
  echo "## Final cevabın kaynağı (taslak / planner / kapı)"
  python - "runs/$FULL" "runs/$NOV" <<'PYF'
import collections, sys
from eval.runs import load_run
for d in sys.argv[1:]:
    rs = load_run(d)
    c = collections.Counter((r["meta"] or {}).get("final_from", "?") for r in rs)
    ok = collections.Counter((r["meta"] or {}).get("final_from", "?") for r in rs if r["correct"])
    print(f"{d}: " + ", ".join(f"{k}={v} (doğru {ok[k]})" for k, v in c.most_common()))
PYF
  echo; echo "# LLM judge'lı puanlama (VTC-Bench yöntemi; katı doğruluk ayrı sütunda)"
  python -m eval.run_eval "runs/$FULL" --compare "runs/$BASE" --judge --no-write; echo
  python -m eval.run_eval "runs/$FULL" --compare "runs/$NOV" --judge --no-write
} > "$OUT/SONUCLAR_${TAG}.md" 2>&1
pack "tablolar"
echo "[$(date +%T)] BİTTİ -> $OUT/SONUCLAR_${TAG}.md"
