#!/bin/bash
#SBATCH --job-name=reembed_visual
#SBATCH --partition=gpu_h200
#SBATCH --gres=shard:15
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/reembed_visual_%j.out
#SBATCH --error=logs/reembed_visual_%j.err

# Regenerate visual_embeddings.npy for every processed video, either with the
# config's default backend or with a caller-supplied one (e.g. signlip).
#
# Usage:
#   sbatch scripts/slurm/reembed_visual.sbatch                                # tagesschau, config default (clip)
#   sbatch scripts/slurm/reembed_visual.sbatch configs/default_nbc.yaml       # NBC, config default
#   sbatch scripts/slurm/reembed_visual.sbatch configs/default.yaml signlip   # tagesschau, SigLIP-SO400M

set -euo pipefail

ROOT=/home/staff_homes/aabusale/desk/video_topic_modeling
CONFIG=${1:-configs/default.yaml}
BACKEND=${2:-}

cd "$ROOT"
mkdir -p logs

source "$ROOT/.vewnConda/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

TAG="reembed_$(basename "$CONFIG" .yaml)"
[[ -n "$BACKEND" ]] && TAG="${TAG}_${BACKEND}"
ln -sfn python3.12 "$ROOT/.vewnConda/bin/$TAG"
PY="$ROOT/.vewnConda/bin/$TAG"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    scontrol update jobid="$SLURM_JOB_ID" name="$TAG" || true
fi

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) as $TAG"
echo "config=$CONFIG backend=${BACKEND:-<from config>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

BACKEND_ARGS=()
[[ -n "$BACKEND" ]] && BACKEND_ARGS+=(--backend "$BACKEND")

# When a non-default backend is supplied, write the outputs under a suffix so
# the canonical visual_embeddings.npy (i.e. the previous backend's) is kept
# alongside for later comparison. The default backend still overwrites in place.
OUT_SUFFIX_ARGS=()
[[ -n "$BACKEND" ]] && OUT_SUFFIX_ARGS+=(--out-suffix "_${BACKEND}")

"$PY" scripts/reembed_visual.py --config "$CONFIG" --device cuda:0 "${BACKEND_ARGS[@]}" "${OUT_SUFFIX_ARGS[@]}"

echo "Done."
