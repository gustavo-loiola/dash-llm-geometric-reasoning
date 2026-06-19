#!/bin/bash
# smoke_phase2b_alambic.sbatch
# Smoke-test do painel de visão Phase 2b no ALAMBIC: roda CADA modelo com
# --limit 1 e gera um relatório estruturado (results/_smoke/smoke_report.json
# + .csv + tabela no stdout) dizendo, por modelo, se passou ou qual o erro.
# É o portão pré-registrado (docs/methodology_decisions.md, 2026-06-18) antes
# da rodada noturna run_phase2b_alambic.sbatch.
#
# Submeter:   sbatch smoke_phase2b_alambic.sbatch
# Acompanhar: tail -f overnight_logs/smoke_<JOBID>.log
# Relatório:  results/_smoke/smoke_report.json  (e .csv)
#
# Pede 2x L40S para que os tiers 27B/32B consigam fazer sharding no smoke.
# A limpeza de pesos por modelo (--cleanup) respeita a cota de 200GB; a
# rodada real re-baixa os pesos.

# ─────────────── Diretivas Slurm ───────────────
#SBATCH --job-name=phase2b_smoke
#SBATCH --partition=kraken
#SBATCH --gres=gpu:nvidia_l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -u

PROJECT_DIR="$HOME/llms-geometric-reasoning"
LOG_DIR="$HOME/overnight_logs"
export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" "$LOG_DIR"

JOBID="${SLURM_JOB_ID:-local}"
RUN_LOG="${LOG_DIR}/smoke_${JOBID}.log"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }

cd "$PROJECT_DIR" || { echo "ERRO: não achei $PROJECT_DIR"; exit 1; }

if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/venv/bin/activate"
else
  echo "ERRO: venv não encontrado em $PROJECT_DIR/venv"; exit 1
fi

log "════════════════════════════════════════════"
log "=== ALAMBIC / kraken — Phase 2b SMOKE (--limit 1, 2x L40S) ==="
log "Job Slurm: $JOBID   |   Nó: $(hostname)"
log "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ' || echo '?')"
log "Stack: $(python -c 'import torch,transformers; print(f"torch {torch.__version__} | transformers {transformers.__version__}")' 2>/dev/null || echo '?')"
log "HF_HOME: $HF_HOME"
log "════════════════════════════════════════════"

# O próprio driver classifica torchvision_missing por modelo; aqui só avisamos.
python -c "import torchvision" 2>/dev/null || log "[aviso] torchvision ausente — esperar erros torchvision_missing."

# O driver sai com código != 0 se algum modelo falhou (error/timeout), então
# o status final do job Slurm reflete o resultado do smoke.
python -m src.12b_smoke_phase2b_visual --image-width 768 --dtype bfloat16 --cleanup 2>&1 | tee -a "$RUN_LOG"
RC=${PIPESTATUS[0]}

log "════════════════════════════════════════════"
log "Smoke terminou (exit $RC). Relatório: $PROJECT_DIR/results/_smoke/smoke_report.json"
log "════════════════════════════════════════════"
exit "$RC"
