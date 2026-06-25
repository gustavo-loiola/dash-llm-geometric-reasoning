#!/bin/bash
# rerun_phase1_tok1024_alambic.sbatch
# RE-RUN do Phase 1 (Exp 1 & 2) com ORÇAMENTO DE TOKENS MAIOR:
#   no-CoT  --max-new-tokens     1024   (era 256)
#   CoT     --cot-max-new-tokens 4096   (era 512/2048)
# Pré-registrado em docs/methodology_decisions.md (entrada 2026-06-25
# "Phase 1 text token budgets raised (no-CoT 256 → 1024, CoT 512/2048 → 4096)
#  into a separate results/raw-tok1024/ bucket").
#
# Submeter:   sbatch rerun_phase1_tok1024_alambic.sbatch
# Acompanhar: tail -f overnight_logs/rerun_tok1024_<JOBID>.log
#
# CHAVE METODOLÓGICA — bucket separado (results/raw-tok1024/), NUNCA results/raw/:
#  src/utils.py:dedupe_generations fica com o MAIOR max_new_tokens por
#  (item_id, variant). Reescrever results/raw/ in-place tornaria as gerações de
#  256 tokens IRRECUPERÁVEIS para análise (o dedupe sempre prefere a de 1024),
#  matando a comparação 256-vs-1024. Por isso cada modelo escreve em
#  results/raw-tok1024/<slug> e é agregado à parte:
#    python -m src.03_compute_phase1_responses --results-raw results/raw-tok1024 \
#           --output data/processed/phase1_responses_tok1024.csv
#
# SEED DE SCORES — copiamos SÓ scores.jsonl de results/raw/<slug> para o bucket
#  novo. Os scores de logprob no-CoT (raw_logprob/dc_pmi) são INDEPENDENTES do
#  orçamento (chave de cache = (prompt, completion), sem max_new_tokens em
#  src/runners/phase1.py:_score_cache_key), então viram cache hit e são reusados
#  byte-a-byte — os regimes de logprob NÃO mudam entre buckets, só a cobertura
#  do verbalized_fc. generations.jsonl NÃO é copiado: a chave de cache de geração
#  inclui max_new_tokens, então tudo regenera a 1024. Os scores de CoT recomputam
#  só quando o traço muda (modelos truncados); _dedupe_scores fica com o
#  timestamp mais novo.
#
# PAINEL — a lista de modelos é DERIVADA de results/raw/*/scores.jsonl, cobrindo
#  exatamente o painel bf16 já comitado e excluindo naturalmente o Gemini hosted
#  (regime-1 only, sem scores.jsonl, e já rodou no orçamento hosted de 1536 —
#  entrada 2026-06-04). O tier 4-bit (results/raw-4bit/) é re-run à parte e
#  OPCIONAL (results/raw-4bit-tok1024/), não coberto aqui.

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=rerun_tok1024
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

# device-map auto = sharding multi-GPU (necessário p/ o 32B; inofensivo p/ os
# menores, que ficam numa GPU só). Orçamentos elevados embutidos aqui.
COMMON_FLAGS="--device-map auto --dtype bfloat16 --log-every 1 --include-cot --max-new-tokens 1024 --cot-max-new-tokens 4096"

SRC_BUCKET="results/raw"          # fonte do seed de scores e do painel
OUT_BUCKET="results/raw-tok1024"  # destino do re-run

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"

# ══════════════════════════════════════════════
# A partir daqui, não precisa editar
# ══════════════════════════════════════════════

export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/rerun_tok1024_${JOBID}.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

cd "$PROJECT_DIR" || { echo "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  echo "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi

# Deriva o painel de results/raw/*/scores.jsonl. O slug → model_id é reversível
# (replace global de '--' por '/'): ids HF têm exatamente uma '/' e os slugs
# exatamente um '--' (orgs/nomes não contêm '--'). Modelos sem scores.jsonl
# (Gemini hosted) ficam de fora por construção.
shopt -s nullglob
MODELS=()
for SF in "$SRC_BUCKET"/*/scores.jsonl; do
  SLUG="$(basename "$(dirname "$SF")")"
  MODELS+=( "${SLUG//--//}" )
done
shopt -u nullglob

if [ ${#MODELS[@]} -eq 0 ]; then
  echo "ERRO: nenhum $SRC_BUCKET/*/scores.jsonl encontrado — nada para re-rodar."; exit 1
fi

log "════════════════════════════════════════════"
log "=== ALAMBIC / kraken — RE-RUN tok1024 (no-CoT 1024 / CoT 4096) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs visíveis: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers; print(f"torch {torch.__version__} | transformers {transformers.__version__}")' 2>/dev/null || echo '?')"
log "Modelos derivados de $SRC_BUCKET/: ${#MODELS[@]}   |   Limpeza por modelo: $CLEANUP_AFTER_EACH"
log "Flags: $COMMON_FLAGS"
log "Bucket: $OUT_BUCKET/ (NUNCA $SRC_BUCKET/)"
log "HF_HOME: $HF_HOME"
log "════════════════════════════════════════════"

declare -A STATUS

for MODEL in "${MODELS[@]}"; do
  SLUG="${MODEL//\//--}"
  MODEL_LOG="${LOG_DIR}/${SLUG}_tok1024_${JOBID}.log"
  OUT_DIR="${OUT_BUCKET}/${SLUG}"
  mkdir -p "$OUT_DIR"

  log "────────────────────────────────────────────"
  log "▶ $MODEL  →  $OUT_DIR"
  log "  log individual: $MODEL_LOG"

  # Seed de scores: só na primeira passada (sem clobber em resume — preservaria
  # os scores de CoT já recomputados). Guarda explícita > cp -n.
  SRC_SCORES="${SRC_BUCKET}/${SLUG}/scores.jsonl"
  if [ -f "$SRC_SCORES" ] && [ ! -f "$OUT_DIR/scores.jsonl" ]; then
    cp "$SRC_SCORES" "$OUT_DIR/scores.jsonl"
    log "  seed: scores.jsonl copiado (logprob no-CoT vira cache hit)"
  fi

  log "  baixando/verificando pesos..."
  if ! hf download "$MODEL" >>"$MODEL_LOG" 2>&1; then
    log "  ⚠ download falhou (licença gated? rede?) — pulando."
    STATUS["$MODEL"]="FALHA (download)"
    continue
  fi

  log "  executando 02_run_phase1 (no-CoT 1024 / CoT 4096, sharding 2x L40S)..."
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
log "Resultados em: $PROJECT_DIR/${OUT_BUCKET}/<slug>/"
log "Logs em: $LOG_DIR"
log "Próximo passo (após sync):"
log "  python -m src.03_compute_phase1_responses --results-raw $OUT_BUCKET --output data/processed/phase1_responses_tok1024.csv"
log "════════════════════════════════════════════"
