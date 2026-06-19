#!/bin/bash
# run_phase2b_alambic.sbatch
# Phase 2b (visual Exp 4) no ALAMBIC: roda a escada Qwen2.5-VL
# (3B / 7B / 32B-Instruct) nas 2x L40S, bf16.
#
# Submeter:   sbatch run_phase2b_alambic.sbatch
# Acompanhar: tail -f overnight_logs/visual_<JOBID>.log
#
# Pré-requisitos (uma vez, no clone do cluster):
#  - venv em $HOME/llms-geometric-reasoning/venv com requirements-gpu.txt
#    MAIS torchvision (processador de imagem do Qwen2.5-VL):
#        pip install -r requirements-gpu.txt
#        pip install torchvision        # casar com torch 2.12.0+cu126
#  - PNGs 768px já versionados em data/processed/exp4_diagrams_png/
#    (pré-renderizados localmente por src/11b_prerender_exp4_pngs.py;
#    o cluster NÃO tem svglib nem os SVGs). Ver
#    docs/methodology_decisions.md (entrada 2026-06-18).
#
# Diferenças vs run_phase1_alambic.sbatch:
#  - Payload é src.12_run_phase2b_visual (não src.02_run_phase1).
#  - Placement por modelo: 3B/7B em 1 GPU (--device cuda); 32B faz
#    sharding nas 2 GPUs (--device-map auto). Mesma cota/política do texto.

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=phase2b_visual
#SBATCH --partition=kraken
#SBATCH --gres=gpu:nvidia_l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -u

# ══════════════════════════════════════════════
# CONFIGURAÇÃO
# ══════════════════════════════════════════════

CLEANUP_AFTER_EACH=true

# Painel multi-família (8 modelos, 4 famílias). Todos inline-image-token,
# então as 3 regimes (FC verbalizada, logprob, DC-PMI) valem para todos.
# Pré-registrado em docs/methodology_decisions.md (2026-06-18, entrada
# original + emenda de expansão multi-família).
MODELS=(
  # Qwen (Alibaba) — escada de escala
  "Qwen/Qwen2.5-VL-3B-Instruct"
  "Qwen/Qwen2.5-VL-7B-Instruct"
  "Qwen/Qwen2.5-VL-32B-Instruct"
  # Gemma 3 (Google) — escada de escala
  "google/gemma-3-4b-it"
  "google/gemma-3-12b-it"
  "google/gemma-3-27b-it"
  # Mistral
  "mistral-community/pixtral-12b"
  # LLaVA
  "llava-hf/llava-onevision-qwen2-7b-ov-hf"
)

# Flags comuns a todos: largura final 768px (legibilidade no GPU), bf16,
# log a cada item. O placement é decidido por modelo no loop abaixo.
COMMON_FLAGS="--image-width 768 --dtype bfloat16 --log-every 1"

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"

# ══════════════════════════════════════════════
# A partir daqui, não precisa editar
# ══════════════════════════════════════════════

export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/visual_${JOBID}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

cd "$PROJECT_DIR" || { echo "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  echo "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi

# Guarda-cabeça: o processador do Qwen2.5-VL importa torchvision. Falhar
# aqui (cedo) é melhor do que no meio do primeiro modelo.
if ! python -c "import torchvision" 2>/dev/null; then
  echo "ERRO: torchvision ausente no venv. Rode: pip install torchvision"; exit 1
fi

log "════════════════════════════════════════════"
log "=== ALAMBIC / kraken — Phase 2b VISUAL (Qwen2.5-VL, 2x L40S) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs visíveis: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers; print(f"torch {torch.__version__} | transformers {transformers.__version__}")' 2>/dev/null || echo '?')"
log "Modelos: ${#MODELS[@]}   |   Limpeza por modelo: $CLEANUP_AFTER_EACH"
log "Flags comuns: $COMMON_FLAGS"
log "HF_HOME: $HF_HOME"
log "════════════════════════════════════════════"

declare -A STATUS

for MODEL in "${MODELS[@]}"; do
  SLUG="${MODEL//\//--}"
  MODEL_LOG="${LOG_DIR}/${SLUG}_${JOBID}.log"

  # Placement por tamanho: tiers ~27B/32B não cabem em 1 L40S (46GB) →
  # sharding nas 2 GPUs com accelerate. Os ≤~12B cabem em 1 GPU.
  case "$MODEL" in
    *32B*|*32b*|*27B*|*27b*) PLACEMENT="--device-map auto" ;;
    *)                       PLACEMENT="--device cuda" ;;
  esac

  log "────────────────────────────────────────────"
  log "▶ $MODEL   ($PLACEMENT)"
  log "  log individual: $MODEL_LOG"

  log "  baixando/verificando pesos..."
  if ! hf download "$MODEL" >>"$MODEL_LOG" 2>&1; then
    log "  ⚠ download falhou (licença gated? rede?) — pulando."
    STATUS["$MODEL"]="FALHA (download)"
    continue
  fi

  log "  executando 12_run_phase2b_visual ..."
  START=$(date +%s)
  if python -m src.12_run_phase2b_visual --model "$MODEL" $PLACEMENT $COMMON_FLAGS >>"$MODEL_LOG" 2>&1; then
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
log "Resultados em: $PROJECT_DIR/results/raw/<slug>/exp4_visual/"
log "Logs em: $LOG_DIR"
log "Próximo passo (local, após sync): python -m src.13_compute_phase2b_visual_responses"
log "                                  python -m src.14_phase2b_visual_paired"
log "                                  python -m src.14b_phase2b_visual_panel"
log "════════════════════════════════════════════"
