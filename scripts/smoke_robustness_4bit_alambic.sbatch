#!/bin/bash
# smoke_robustness_4bit_alambic.sbatch
# SMOKE TEST (--limit 1 per model) for BOTH new final-week sbatch scripts:
#   - run_phase2b_robustness_alambic.sbatch  (vision re-render, 512/1024 px)
#   - run_phase1_4bit_alambic.sbatch         (70B-class 4-bit + precision controls)
#
# Goal: catch wiring errors cheaply BEFORE the overnight runs — flags, output
# dirs, the PNG / bitsandbytes / torchvision guards, gated-auth, image-token
# mismatch, OOM, the 4-bit NF4 load path — by running exactly one item per
# model. Exits non-zero if ANY model fails, so it is a usable gate.
#
# Submeter:   sbatch scripts/smoke_robustness_4bit_alambic.sbatch
# Acompanhar: tail -f overnight_logs/smoke_rob4bit_<JOBID>.log
#
# Pré-requisitos (mesmos das duas runs reais):
#  - venv em $HOME/llms-geometric-reasoning/venv (requirements-gpu.txt)
#  - pip install torchvision        (vision)
#  - pip install bitsandbytes       (4-bit)
#  - PNGs 512px E 1024px versionados em data/processed/exp4_diagrams_png/
#
# ⚠ CUSTO: o smoke 4-bit baixa o checkpoint bf16 INTEIRO de cada modelo. Os
#  controles (32B ≈65GB, 8B ≈16GB) são baratos; os 70B-class (72B ≈145GB,
#  70B ≈141GB) NÃO são. INCLUDE_HEAVY_70B=false roda só os controles — já
#  valida todo o caminho de carga NF4. Deixe true para tocar cada modelo
#  (como pedido), false para um smoke de fiação rápido.
#
# Saídas vão para results/_smoke_rob4bit/ (isolado dos buckets reais). Limpe
# depois:  rm -rf results/_smoke_rob4bit

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=smoke_rob4bit
#SBATCH --partition=kraken
#SBATCH --gres=gpu:nvidia_l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -u

# ══════════════════════════════════════════════
# CONFIGURAÇÃO
# ══════════════════════════════════════════════

CLEANUP_AFTER_EACH=true          # apaga pesos após cada modelo (cota 200GB)
SMOKE_DIR="results/_smoke_rob4bit"
SMOKE_WIDTH=512                  # 1 largura basta p/ validar o caminho do runner
INCLUDE_HEAVY_70B=true           # false => só os controles 4-bit (smoke rápido)

# Painel visual (igual ao run_phase2b_robustness_alambic.sbatch).
VISION_MODELS=(
  "Qwen/Qwen2.5-VL-3B-Instruct"
  "Qwen/Qwen2.5-VL-7B-Instruct"
  "Qwen/Qwen2.5-VL-32B-Instruct"
  "google/gemma-3-4b-it"
  "google/gemma-3-12b-it"
  "google/gemma-3-27b-it"
  "mistral-community/pixtral-12b"
  "llava-hf/llava-onevision-qwen2-7b-ov-hf"
)

# Controles de precisão 4-bit primeiro (baratos), depois os 70B-class.
CONTROL_4BIT_MODELS=(
  "Qwen/Qwen2.5-32B-Instruct"
  "Qwen/Qwen2.5-32B"
  "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.1-8B"
)
HEAVY_4BIT_MODELS=(
  "Qwen/Qwen2.5-72B-Instruct"
  "meta-llama/Llama-3.1-70B-Instruct"
  #"Qwen/Qwen2.5-72B"
  #"meta-llama/Llama-3.1-70B"
)

# Flags por payload (espelham as runs reais; só acrescentam --limit 1).
VISION_FLAGS="--dtype bfloat16 --log-every 1 --limit 1 --image-width ${SMOKE_WIDTH}"
FOURBIT_FLAGS="--load-in-4bit --dtype bfloat16 --include-cot --log-every 1 --limit 1"

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"

# ══════════════════════════════════════════════
# A partir daqui, não precisa editar
# ══════════════════════════════════════════════

export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/smoke_rob4bit_${JOBID}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

# Primeira linha do RUN_LOG já aqui, ANTES dos guard-checks, para que
# overnight_logs/smoke_rob4bit_<JOBID>.log exista assim que o job começa e
# capture qualquer falha de guard (venv/torchvision/bitsandbytes/PNGs). A
# saída completa (incl. estes guards) também vai para o .out/.err do Slurm,
# que fica no diretório de submissão, não em overnight_logs.
log "════ SMOKE start: job $JOBID em $(hostname) — checando guards… ════"
log "RUN_LOG: $RUN_LOG   |   .out/.err do Slurm ficam no diretório de submissão"

cd "$PROJECT_DIR" || { log "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  log "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi
log "venv ativo  |  python = $(command -v python)  |  $(python --version 2>&1)"

# Guarda-cabeças. NÃO esconde o stderr: um pacote instalado mas que falha no
# import (ex.: bitsandbytes incompatível com a torch/CUDA do venv) é uma causa
# diferente de "não instalado", e antes ambas viravam um genérico "ausente".
# Aqui mostramos o erro real de import + o python em uso.
check_import() {  # $1=módulo  $2=dica-de-instalação
  local mod="$1" hint="$2" err
  log "guard: import $mod…"
  if ! err=$(python -c "import $mod" 2>&1); then
    log "ERRO: '$mod' NÃO importável no venv do sbatch ($PROJECT_DIR/venv):"
    log "      python   = $(command -v python)"
    log "      pip-mostra: $(python -m pip show "$mod" 2>/dev/null | sed -n 's/^Location: /loc=/p; s/^Version: /v=/p' | paste -sd' ' -)"
    log "      $hint"
    log "      ── traceback do import ──"
    printf '%s\n' "$err" | sed 's/^/      | /' | tee -a "$RUN_LOG"
    exit 1
  fi
}
check_import torchvision "pip install torchvision  (casar com torch 2.12.0+cu126 do venv)"
check_import bitsandbytes "pip install -U bitsandbytes  (GPU-only; precisa casar com a torch/CUDA do venv — confira numa GPU, não no login node)"
for W in 512 1024; do
  if ! ls data/processed/exp4_diagrams_png/*_w"${W}".png >/dev/null 2>&1; then
    log "ERRO: faltam PNGs _w${W}.png. Rode local:"
    log "      python -m src.11b_prerender_exp4_pngs --image-width ${W}"
    log "      git add -f data/processed/exp4_diagrams_png/*_w${W}.png"
    exit 1
  fi
done
log "guards OK."

# Monta a lista 4-bit conforme o toggle.
FOURBIT_MODELS=("${CONTROL_4BIT_MODELS[@]}")
if [ "$INCLUDE_HEAVY_70B" = "true" ]; then
  FOURBIT_MODELS+=("${HEAVY_4BIT_MODELS[@]}")
fi

log "════════════════════════════════════════════"
log "=== SMOKE (--limit 1) — robustez visual + 4-bit (2x L40S) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers,bitsandbytes; print(f"torch {torch.__version__} | tf {transformers.__version__} | bnb {bitsandbytes.__version__}")' 2>/dev/null || echo '?')"
log "Vision: ${#VISION_MODELS[@]} modelos @ ${SMOKE_WIDTH}px   |   4-bit: ${#FOURBIT_MODELS[@]} modelos (heavy70B=$INCLUDE_HEAVY_70B)"
log "Saídas: $SMOKE_DIR   |   Limpeza por modelo: $CLEANUP_AFTER_EACH"
log "════════════════════════════════════════════"

declare -A STATUS
N_FAIL=0

cleanup_weights() {
  local slug="$1"
  if [ "$CLEANUP_AFTER_EACH" = "true" ]; then
    local cache_path="$HF_HOME/hub/models--${slug}"
    [ -d "$cache_path" ] && { log "    limpando pesos: $cache_path"; rm -rf "$cache_path"; }
  fi
}

run_one() {
  # $1=label  $2=model  $3=command-string
  local label="$1" model="$2" cmd="$3" slug="${2//\//--}"
  local mlog="${LOG_DIR}/${slug}_${label}_${JOBID}.log"
  log "  ▶ [$label] $model"
  if ! hf download "$model" >>"$mlog" 2>&1; then
    log "    ⚠ download falhou (gated? rede? cota?) — veja $mlog"
    STATUS["$label | $model"]="FALHA (download)"; N_FAIL=$((N_FAIL+1)); return
  fi
  local start; start=$(date +%s)
  if eval "$cmd" >>"$mlog" 2>&1; then
    log "    ✓ ok em $(( ($(date +%s)-start) ))s"
    STATUS["$label | $model"]="OK"
  else
    local code=$?
    log "    ✗ FALHOU (exit $code) — veja $mlog"
    STATUS["$label | $model"]="FALHA (exit $code)"; N_FAIL=$((N_FAIL+1))
  fi
  cleanup_weights "$slug"
}

# ── Smoke 1/2: robustez visual (placement por tamanho, como a run real) ──
log "── Vision robustness smoke ──"
for MODEL in "${VISION_MODELS[@]}"; do
  SLUG="${MODEL//\//--}"
  case "$MODEL" in
    *32B*|*32b*|*27B*|*27b*) PLACEMENT="--device-map auto" ;;
    *)                       PLACEMENT="--device cuda" ;;
  esac
  OUT="${SMOKE_DIR}/vision-w${SMOKE_WIDTH}/${SLUG}/exp4_visual"
  run_one "vision" "$MODEL" \
    "python -m src.12_run_phase2b_visual --model '$MODEL' $PLACEMENT $VISION_FLAGS --output-dir '$OUT'"
done

# ── Smoke 2/2: 4-bit (--load-in-4bit força device_map=auto no adapter) ──
log "── 4-bit smoke ──"
for MODEL in "${FOURBIT_MODELS[@]}"; do
  SLUG="${MODEL//\//--}"
  OUT="${SMOKE_DIR}/4bit/${SLUG}"
  run_one "4bit" "$MODEL" \
    "python -m src.02_run_phase1 --model '$MODEL' $FOURBIT_FLAGS --output-dir '$OUT'"
done

log "════════════════════════════════════════════"
log "=== RESUMO DO SMOKE ==="
for KEY in "${!STATUS[@]}"; do
  log "  ${STATUS[$KEY]}  ←  $KEY"
done
log "Falhas: $N_FAIL"
log "Saídas de smoke em: $PROJECT_DIR/$SMOKE_DIR  (apague depois: rm -rf $SMOKE_DIR)"
log "════════════════════════════════════════════"

# Gate: exit não-zero se algo falhou, p/ travar antes da run real.
[ "$N_FAIL" -eq 0 ] || exit 1
