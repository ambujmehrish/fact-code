#!/bin/bash
#SBATCH --job-name=fact-vocoder-train
#SBATCH --partition=boost_usr_prod
#SBATCH --account=CHANGE_ME
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs
if [ -n "${FACT_MODULES:-}" ]; then module purge; module load $FACT_MODULES; fi
source "${FACT_ENV:-$WORK/fact/fact_env.sh}"
source "${SLURM_SUBMIT_DIR:-.}/slurm/_provenance.sh"
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1   # 7 audio-decoding workers per GPU use the cores

D=${FACT_DATA:-$FACT_BASE}
RUN=${RUN:-vocoder}
CKPT_DIR=${FACT_RUNS:-$D/runs}/$RUN
RESUME_ARG=""
LATEST=$(ls "$CKPT_DIR"/step_*.pt 2>/dev/null | sort | tail -1 || true)
[ -n "$LATEST" ] && RESUME_ARG="--resume $LATEST"
if [ -z "$LATEST" ] && [ -n "${REQUIRE_RESUME:-}" ]; then
    echo "REQUIRE_RESUME set but no checkpoint in $CKPT_DIR - refusing to start from scratch"; exit 1
fi
echo "RUN=$RUN resume=${LATEST:-none} EXTRA=${EXTRA:-}"
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
STEPS=${STEPS:-250000}

srun torchrun \
    --nnodes="$SLURM_JOB_NUM_NODES" \
    --nproc_per_node=4 \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    -m fact.train.stage_c_vocoder \
    --steps "$STEPS" \
    --config "${CONFIG:-configs/fact_base.yaml}" \
    --manifest "${MANIFEST:-$D/manifests/train.tsv}" \
    --dev-manifest "${DEV_MANIFEST:-$D/manifests/dev.tsv}" \
    --ckpt-dir "$CKPT_DIR" \
    --num-workers 7 \
    $RESUME_ARG ${EXTRA:-}
