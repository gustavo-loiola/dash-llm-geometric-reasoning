#!/bin/bash
# run_phase1_4bit_alambic.sbatch
# Phase 1 — PONTO DE ESCALA 70B via 4-bit (NF4) + CONTROLES DE PRECISÃO.
# Pré-registrado em docs/methodology_decisions.md (entrada 2026-06-24
# "70B-class scale point via 4-bit quantization + precision controls").
#
# Submeter:   sbatch run_phase1_4bit_alambic.sbatch
# Acompanhar: tail -f overnight_logs/run4bit_<JOBID>.log
#
# CHAVE METODOLÓGICA — bucket separado (results/raw-4bit/), NUNCA results/raw/:
#  src/03 varre results/raw/**/scores.jsonl e chaveia por model_id, que é
#  IDÊNTICO entre a run bf16 e a 4-bit do mesmo modelo. Jogar um dir 4-bit em
#  results/raw/ (a) juntaria silenciosamente um modelo quantizado ao headline
#  bf16 homogêneo e (b) colidiria o slug com seu gêmeo bf16. Por isso cada run
#  4-bit usa --output-dir results/raw-4bit/<slug>. Agregação à parte:
#    python -m src.03_compute_phase1_responses --results-raw results/raw-4bit \
#           --output data/processed/phase1_responses_4bit.csv
#
# Pré-requisitos (uma vez, no clone do cluster):
#  - venv em $HOME/llms-geometric-reasoning/venv com requirements-gpu.txt
#  - bitsandbytes (GPU-only, AUSENTE do freeze por padrão):
#        pip install bitsandbytes
#    Depois das runs, reconciliar o pin: pip freeze > requirements-gpu.txt (§5.4).
#
# QUOTA: 4-bit baixa o checkpoint bf16 INTEIRO e quantiza no load — o download
#  é tamanho cheio (Qwen2.5-72B ≈145GB, Llama-3.1-70B ≈141GB). Com
#  CLEANUP_AFTER_EACH=true só um reside por vez → cabe na cota de 200GB, mas é
#  o passo mais apertado. Garanta folga em $HF_HOME antes do 72B.
#
# Diferenças vs run_phase1_alambic.sbatch (escala bf16):
#  - COMMON_FLAGS inclui --load-in-4bit (força device_map=auto no adapter).
#  - --output-dir por modelo aponta para results/raw-4bit/<slug>.

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=phase1_4bit
#SBATCH --partition=kraken
#SBATCH --gres=gpu:nvidia_l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -u

# ══════════════════════════════════════════════
# CONFIGURAÇÃO
# ══════════════════════════════════════════════

CLEANUP_AFTER_EACH=true

# Ordem = prioridade (se a cota/tempo apertar, os de cima são os essenciais):
# primeiro os CONTROLES de precisão (âncoras que temos em bf16 sob results/raw/),
# depois os instruct 70B-class (mais centrais p/ H1/H2), por fim os base.
MODELS=(
  # Controles de precisão (âncoras bf16: Qwen2.5-32B e Llama-3.1-8B já em results/raw/)
  "Qwen/Qwen2.5-32B-Instruct"
  "Qwen/Qwen2.5-32B"
  "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.1-8B"
  # 70B-class instruct
  "Qwen/Qwen2.5-72B-Instruct"
  "meta-llama/Llama-3.1-70B-Instruct"
  # 70B-class base
  "Qwen/Qwen2.5-72B"
  "meta-llama/Llama-3.1-70B"
)

# 4-bit NF4 (compute bf16, double-quant é default do adapter). --load-in-4bit
# já força device_map=auto (sharding nas 2x L40S). --include-cot p/ casar com
# o painel bf16. O --output-dir entra por modelo no loop.
COMMON_FLAGS="--load-in-4bit --dtype bfloat16 --log-every 1 --include-cot"

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"

# ══════════════════════════════════════════════
# A partir daqui, não precisa editar
# ══════════════════════════════════════════════

export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/run4bit_${JOBID}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

cd "$PROJECT_DIR" || { echo "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  echo "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi

# Guarda-cabeça: bitsandbytes é obrigatório p/ 4-bit. Falhar cedo é melhor do
# que no load do primeiro modelo.
if ! python -c "import bitsandbytes" 2>/dev/null; then
  echo "ERRO: bitsandbytes ausente no venv (GPU-only). Rode: pip install bitsandbytes"; exit 1
fi

log "════════════════════════════════════════════"
log "=== ALAMBIC / kraken — Phase 1 4-BIT (70B-class + controles, 2x L40S) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs visíveis: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers,bitsandbytes; print(f"torch {torch.__version__} | transformers {transformers.__version__} | bnb {bitsandbytes.__version__}")' 2>/dev/null || echo '?')"
log "Modelos: ${#MODELS[@]}   |   Limpeza por modelo: $CLEANUP_AFTER_EACH"
log "Flags: $COMMON_FLAGS"
log "Bucket: results/raw-4bit/ (NUNCA results/raw/)"
log "HF_HOME: $HF_HOME"
log "════════════════════════════════════════════"

declare -A STATUS

for MODEL in "${MODELS[@]}"; do
  SLUG="${MODEL//\//--}"
  MODEL_LOG="${LOG_DIR}/${SLUG}_4bit_${JOBID}.log"
  OUT_DIR="results/raw-4bit/${SLUG}"

  log "────────────────────────────────────────────"
  log "▶ $MODEL  →  $OUT_DIR"
  log "  log individual: $MODEL_LOG"

  log "  baixando/verificando pesos (tamanho cheio bf16)..."
  if ! hf download "$MODEL" >>"$MODEL_LOG" 2>&1; then
    log "  ⚠ download falhou (licença gated? rede? cota?) — pulando."
    STATUS["$MODEL"]="FALHA (download)"
    continue
  fi

  log "  executando 02_run_phase1 (4-bit NF4, sharding 2x L40S)..."
  START=$(date +%s)
  if python -m src.02_run_phase1 --model "$MODEL" $COMMON_FLAGS --output-dir "$OUT_DIR" >>"$MODEL_LOG" 2>&1; then
    ELAPSED=$(( $(date +%s) - START ))
    log "  ✓ concluído em $((ELAPSED/60))min $((ELAPSED%60))s"
    STATUS["$MODEL"]="OK"
  else
    CODE=$?
    ELAPSED=$(( $(date +%s) - START ))
    log "  ✗ FALHOU (exit $CODE) após $((ELAPSED/60))min — veja $MODEL_LOG"
    STATUS["$MODEL"]="FALHA (exit $CODE)"
  fi

  if [ "$CLEANUP_AFTER_EACH" = "true" ]; then
    CACHE_PATH="$HF_HOME/hub/models--${SLUG}"
    if [ -d "$CACHE_PATH" ]; then
      log "  limpando pesos: $CACHE_PATH"
      rm -rf "$CACHE_PATH"
    fi
  fi
done

log "════════════════════════════════════════════"
log "=== RESUMO FINAL ==="
for MODEL in "${MODELS[@]}"; do
  log "  ${STATUS[$MODEL]:-NÃO RODOU}  ←  $MODEL"
done
log "Resultados em: $PROJECT_DIR/results/raw-4bit/<slug>/"
log "Logs em: $LOG_DIR"
log "Próximo passo (local, após sync):"
log "  python -m src.03_compute_phase1_responses --results-raw results/raw-4bit --output data/processed/phase1_responses_4bit.csv"
log "  python -m src.19_phase1_precision_scale_4bit   # bf16-vs-4bit + escala → table20/fig21"
log "════════════════════════════════════════════"
