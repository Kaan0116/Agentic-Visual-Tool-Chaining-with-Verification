#!/usr/bin/env bash
# Kaggle (GPU T4 x2) üzerinde v4 ablation kollarını AYNI OTURUMDA koşar, sonra tabloları üretir.
# Notebook'u "Save & Run All (Commit)" ile çalıştırın: tarayıcı kapalıyken de sürer, çıktılar saklanır.
#
#   bash kaggle/run_dev_parallel.sh [TAG] [SPLIT] [MAX_STEPS]      ör.  bash kaggle/run_dev_parallel.sh v4 dev 6
#
# Ortam değişkenleri:
#   ARMS="baseline agent_free agent_verif_free agent_verif_strict agent_verif_veto agent_verif2_strict"
#        koşulacak kollar (eval/ablation.py ARMS). Test bölmesinde bütçe için azaltın, ör.
#        ARMS="baseline agent_free agent_verif_strict"
#   REPEAT=k        baseline kolunu k kez koş (2..k. tekrar LLM önbelleği olmadan): eval.noise gürültü tahmini
#   DETERMINISTIC=0|1  1: OLLAMA_NUM_PARALLEL=1 (yavaş, tekrarlanabilir). Verilmezse config'teki
#                   llm.ollama.deterministic okunur (varsayılan false: 3 paralel istek, hızlı)
#   CONFIG=configs/kaggle.yaml   EXTRA="--provider mock --limit 1" (yalnızca deneme)   POLL=60 (sn)
#   OUT=/kaggle/working
#
# Çıktılar (OUT): results_<TAG>.zip (runs + logs, her koldan sonra güncellenir), SONUCLAR_<TAG>.md (tablolar),
# log_*.txt, ollama.log
set -u
TAG="${1:-v4}"; SPLIT="${2:-dev}"; N="${3:-6}"
EXTRA="${EXTRA:-}"
ARMS="${ARMS:-baseline agent_free agent_verif_free agent_verif_strict agent_verif_veto agent_verif2_strict}"
REPEAT="${REPEAT:-1}"
CONFIG="${CONFIG:-configs/kaggle.yaml}"
POLL="${POLL:-60}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-/kaggle/working}"
mkdir -p "$OUT"; cd "$REPO"

if [ -z "${DETERMINISTIC:-}" ]; then
  DETERMINISTIC=$(python -c "from common.config import load_config; c=load_config('$CONFIG'); \
print(1 if ((c.get('llm') or {}).get('ollama') or {}).get('deterministic') else 0)" 2>/dev/null || echo 0)
fi
NUM_PARALLEL=3; [ "$DETERMINISTIC" = "1" ] && NUM_PARALLEL=1
echo "[$(date +%T)] TAG=$TAG SPLIT=$SPLIT N=$N ARMS=($ARMS) REPEAT=$REPEAT deterministic=$DETERMINISTIC (NUM_PARALLEL=$NUM_PARALLEL)"

# Ollama: iki model aynı anda bellekte (planner GPU0, metin modeli GPU1)
pkill -f "ollama serve" 2>/dev/null; sleep 3
OLLAMA_NUM_PARALLEL=$NUM_PARALLEL OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=-1 \
  nohup ollama serve > "$OUT/ollama.log" 2>&1 &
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
arm_flags () { python -c "from eval.ablation import ARMS; print(' '.join(ARMS['$1']))"; }

par () {  # $1 = run-id, sonrası agent.run'a ek argümanlar; 3 kategori paralel
  local rid="$1"; shift
  local pids=()
  for c in ocr counting chart; do
    python -m agent.run --config "$CONFIG" --split "$SPLIT" --categories "$c" --run-id "$rid" $EXTRA "$@" \
      > "$OUT/log_${rid}_${c}.txt" 2>&1 &
    pids+=("$!")
  done
  # Yalnızca bu üç işlemi bekle (ollama serve gibi başka arka plan işleri sayılmaz)
  while :; do
    sleep "$POLL"
    local alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
    echo "[$(date +%T)] $rid: $(count "$rid") soru bitti ($alive işlem çalışıyor)"
    [ "$alive" -eq 0 ] && break
  done
  wait "${pids[@]}" 2>/dev/null
  echo "[$(date +%T)] $rid tamam: $(count "$rid") soru"
}

BASE="${TAG}_${SPLIT}_baseline"
run_baseline () {  # $1 = run-id, sonrası ek argümanlar
  local rid="$1"; shift
  python -m baseline.run_baseline --config "$CONFIG" --split "$SPLIT" --run-id "$rid" $EXTRA "$@" \
    >> "$OUT/log_${rid}.txt" 2>&1
}

run_all () {
  for a in $ARMS; do
    if [ "$a" = "baseline" ]; then
      run_baseline "$BASE"; pack "$BASE"
      for k in $(seq 2 "$REPEAT"); do run_baseline "${BASE}_r$k" --no-cache; pack "${BASE}_r$k"; done
    else
      rid="${TAG}_${SPLIT}_${a}_n${N}"
      # shellcheck disable=SC2046
      par "$rid" --max-steps "$N" $(arm_flags "$a"); pack "$rid"
    fi
  done
}
run_all

# Hatalı (LLM erişilemedi) biten item'lar varsa bir tur daha: resume yalnızca onları koşar
if grep -lq '"stopped_by": "error"' runs/"${TAG}_${SPLIT}"_*/*.json 2>/dev/null; then
  echo "[$(date +%T)] hatalı item'lar yeniden deneniyor"
  run_all
fi

JUDGE_EXTRA=""
case "$EXTRA" in *"--provider mock"*) JUDGE_EXTRA="--judge-provider mock" ;; esac  # deneme koşusunda judge da sahte

STRICT="runs/${TAG}_${SPLIT}_agent_verif_strict_n${N}"
[ -d "$STRICT" ] || STRICT="$(ls -d runs/${TAG}_${SPLIT}_agent_*_n${N} 2>/dev/null | tail -1)"
{
  echo "# Sonuçlar: $TAG / $SPLIT / N=$N  ($(date))"
  echo "Kollar: $ARMS | deterministik: $DETERMINISTIC | baseline tekrarı: $REPEAT"; echo
  python -m eval.ablation table --split "$SPLIT" --tag "$TAG"; echo
  if [ -n "$STRICT" ] && [ -d "$STRICT" ]; then
    [ -d "runs/$BASE" ] && python -m eval.run_eval "$STRICT" --compare "runs/$BASE"; echo
    python -m eval.verifier_stats "$STRICT"; echo
    python -m eval.toolchain_analysis "$STRICT" --csv; echo
  fi
  if [ "$REPEAT" -gt 1 ]; then
    echo "## Ölçüm gürültüsü (baseline x $REPEAT)"
    python -m eval.noise --glob "${BASE}*"; echo
  fi
  echo "## Bağlam sınırı ve çağrı özeti"
  python -m eval.cost_report; echo
  echo "# LLM judge'lı puanlama (VTC-Bench yöntemi; katı doğruluk ayrı sütunda)"
  python -m eval.ablation table --split "$SPLIT" --tag "$TAG" --judge $JUDGE_EXTRA --no-write
} > "$OUT/SONUCLAR_${TAG}.md" 2>&1
pack "tablolar"
echo "[$(date +%T)] BİTTİ -> $OUT/SONUCLAR_${TAG}.md"
