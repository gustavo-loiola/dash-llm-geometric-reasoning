#!/bin/bash
# run_phase2b_robustness_alambic.sbatch
# Phase 2b — ROBUSTEZ DE RESOLUÇÃO (re-render). Re-roda o MESMO painel de 8
# modelos visuais nas MESMAS 16 itens × 2 condições × 3 regimes, mudando só a
# largura de rasterização: 512px e 1024px (o canônico 768px já está em
# results/raw/). Pré-registrado em docs/methodology_decisions.md (entrada
# 2026-06-24 "Phase 2b vision re-render robustness").
#
# Submeter:   sbatch run_phase2b_robustness_alambic.sbatch
# Acompanhar: tail -f overnight_logs/visual_robust_<JOBID>.log
#
# Pré-requisitos (uma vez, no clone do cluster):
#  - venv em $HOME/llms-geometric-reasoning/venv com requirements-gpu.txt
#    MAIS torchvision (igual ao run_phase2b_alambic.sbatch).
#  - PNGs 512px E 1024px já versionados em data/processed/exp4_diagrams_png/
#    (pré-renderizados localmente:
#        python -m src.11b_prerender_exp4_pngs --image-width 512
#        python -m src.11b_prerender_exp4_pngs --image-width 1024
#        git add -f data/processed/exp4_diagrams_png/*_w512.png *_w1024.png
#    O cluster NÃO tem svglib; ele só consome os bytes versionados, cujo
#    SHA-256 entra na chave de cache do runner).
#
# CHAVE METODOLÓGICA — bucket separado por resolução:
#  Cada largura escreve em results/raw-vision-w<W>/<slug>/exp4_visual/, NUNCA
#  no mesmo diretório do 768px. O schema de linha grava image_sha256 mas NÃO a
#  largura, e src/13 agrupa por (item_id, image_condition) só — misturar duas
#  larguras num mesmo dir juntaria os candidatos das duas no mesmo argmax e
#  corromperia o resultado. Ver a entrada 2026-06-24.

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=phase2b_robust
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

# Larguras de robustez (o 768px canônico NÃO entra aqui — já está em
# results/raw/). Cada largura vai para seu próprio bucket.
WIDTHS=(512 1024)

# MESMO painel de 8 modelos do run_phase2b_alambic.sbatch.
MODELS=(
  "Qwen/Qwen2.5-VL-3B-Instruct"
  "Qwen/Qwen2.5-VL-7B-Instruct"
  "Qwen/Qwen2.5-VL-32B-Instruct"
  "google/gemma-3-4b-it"
  "google/gemma-3-12b-it"
  "google/gemma-3-27b-it"
  "mistral-community/pixtral-12b"
  "llava-hf/llava-onevision-qwen2-7b-ov-hf"
)

# bf16, log a cada item. A largura e o output-dir entram por (modelo, largura)
# no loop. O placement é decidido por modelo.
COMMON_FLAGS="--dtype bfloat16 --log-every 1"

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"

# ══════════════════════════════════════════════
# A partir daqui, não precisa editar
# ══════════════════════════════════════════════

export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/visual_robust_${JOBID}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

cd "$PROJECT_DIR" || { echo "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  echo "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi

if ! python -c "import torchvision" 2>/dev/null; then
  echo "ERRO: torchvision ausente no venv. Rode: pip install torchvision"; exit 1
fi

# Guarda-cabeça: os PNGs das larguras de robustez precisam estar versionados
# (o cluster não rasteriza). Falhar cedo é melhor do que no meio do run.
for W in "${WIDTHS[@]}"; do
  if ! ls data/processed/exp4_diagrams_png/*_w"${W}".png >/dev/null 2>&1; then
    echo "ERRO: faltam PNGs _w${W}.png em data/processed/exp4_diagrams_png/."
    echo "      Rode local: python -m src.11b_prerender_exp4_pngs --image-width ${W}"
    echo "      e versione: git add -f data/processed/exp4_diagrams_png/*_w${W}.png"
    exit 1
  fi
done

log "════════════════════════════════════════════"
log "=== ALAMBIC / kraken — Phase 2b ROBUSTEZ (larguras: ${WIDTHS[*]}) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs visíveis: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers; print(f"torch {torch.__version__} | transformers {transformers.__version__}")' 2>/dev/null || echo '?')"
log "Modelos: ${#MODELS[@]}   |   Larguras: ${#WIDTHS[@]}   |   Limpeza por modelo: $CLEANUP_AFTER_EACH"
log "Flags comuns: $COMMON_FLAGS"
log "HF_HOME: $HF_HOME"
log "════════════════════════════════════════════"

declare -A STATUS

# Modelo no loop externo (baixa uma vez), largura no interno (roda ambas antes
# de limpar os pesos).
for MODEL in "${MODELS[@]}"; do
  SLUG="${MODEL//\//--}"

  case "$MODEL" in
    *32B*|*32b*|*27B*|*27b*) PLACEMENT="--device-map auto" ;;
    *)                       PLACEMENT="--device cuda" ;;
  esac

  log "────────────────────────────────────────────"
  log "▶ $MODEL   ($PLACEMENT)"

  log "  baixando/verificando pesos..."
  if ! hf download "$MODEL" >>"${LOG_DIR}/${SLUG}_${JOBID}.log" 2>&1; then
    log "  ⚠ download falhou (licença gated? rede?) — pulando todas as larguras."
    for W in "${WIDTHS[@]}"; do STATUS["$MODEL@w$W"]="FALHA (download)"; done
    continue
  fi

  for W in "${WIDTHS[@]}"; do
    OUT_DIR="results/raw-vision-w${W}/${SLUG}/exp4_visual"
    MODEL_LOG="${LOG_DIR}/${SLUG}_w${W}_${JOBID}.log"
    log "  ↳ largura ${W}px → ${OUT_DIR}"
    START=$(date +%s)
    if python -m src.12_run_phase2b_visual --model "$MODEL" $PLACEMENT $COMMON_FLAGS \
        --image-width "$W" --output-dir "$OUT_DIR" >>"$MODEL_LOG" 2>&1; then
      ELAPSED=$(( $(date +%s) - START ))
      log "    ✓ ${W}px concluído em $((ELAPSED/60))min $((ELAPSED%60))s"
      STATUS["$MODEL@w$W"]="OK"
    else
      CODE=$?
      ELAPSED=$(( $(date +%s) - START ))
      log "    ✗ ${W}px FALHOU (exit $CODE) após $((ELAPSED/60))min — veja $MODEL_LOG"
      STATUS["$MODEL@w$W"]="FALHA (exit $CODE)"
    fi
  done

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
  for W in "${WIDTHS[@]}"; do
    log "  ${STATUS[$MODEL@w$W]:-NÃO RODOU}  ←  $MODEL @ ${W}px"
  done
done
log "Resultados em: $PROJECT_DIR/results/raw-vision-w<W>/<slug>/exp4_visual/"
log "Logs em: $LOG_DIR"
log "Próximo passo (local, após sync), por largura W em ${WIDTHS[*]}:"
log "  python -m src.13_compute_phase2b_visual_responses --results-raw results/raw-vision-w<W> --output data/processed/exp4_visual_responses_w<W>.csv"
log "  python -m src.14b_phase2b_visual_panel --input data/processed/exp4_visual_responses_w<W>.csv --output-table results/tables/table09_exp4_visual_panel_w<W>.csv --output-fig-base results/figures/fig11_exp4_visual_panel_w<W>"
log "  python -m src.14g_phase2b_visual_resolution_robustness   # junta 512/768/1024 → table19/fig20"
log "════════════════════════════════════════════"
