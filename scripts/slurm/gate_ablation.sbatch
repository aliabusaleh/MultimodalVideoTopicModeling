#!/bin/bash
#SBATCH --job-name=gate_ablation
#SBATCH --partition=gpu_h200
#SBATCH --gres=shard:15
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/gate_ablation_%j.out
#SBATCH --error=logs/gate_ablation_%j.err

# Gate ablation: re-runs topic modeling + metrics for each fusion variant so the
# "Concat+Interactions (no gate)" column (s_i = 1) sits next to the gated
# multimodal representation and the plain concatenation baseline.
#
# Everything is rebuilt from the cached artifacts in the config's processed_dir
# (segments, audio and visual embeddings), so ASR, frame selection and CLIP are
# not recomputed and the source videos are not needed. Results go to a separate
# output root, leaving the main run's outputs untouched.
#
# Usage:
#   sbatch scripts/slurm/gate_ablation.sbatch
#   sbatch scripts/slurm/gate_ablation.sbatch configs/default_noseed.yaml 2026-01-01 2026-04-21
#   # NBC stems carry no date prefix -> pass "all" to disable date filtering:
#   sbatch scripts/slurm/gate_ablation.sbatch configs/default_nbc.yaml all all data/output_gate_ablation_nbc

set -euo pipefail

ROOT=/home/staff_homes/aabusale/desk/video_topic_modeling
CONFIG=${1:-configs/default.yaml}
FROM_DATE=${2:-2026-01-01}
TO_DATE=${3:-2026-04-21}
OUTPUT_DIR=${4:-$ROOT/data/output_gate_ablation}

cd "$ROOT"
mkdir -p logs "$OUTPUT_DIR"

source "$ROOT/.vewnConda/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# nvidia-smi reports the interpreter path, so run through a per-run symlink
# inside the venv (keeps pyvenv.cfg discovery intact) to make the GPU process
# list readable: "...Conda/bin/gate_default_nbc_noseed" instead of "python".
TAG="gate_$(basename "$CONFIG" .yaml)"
ln -sfn python3.12 "$ROOT/.vewnConda/bin/$TAG"
PY="$ROOT/.vewnConda/bin/$TAG"

# Match the Slurm job name to the same tag so squeue and nvidia-smi agree.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    scontrol update jobid="$SLURM_JOB_ID" name="$TAG" || true
fi

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) as $TAG"
echo "config=$CONFIG range=$FROM_DATE..$TO_DATE output=$OUTPUT_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

DATE_ARGS=()
[[ "$FROM_DATE" != "all" && -n "$FROM_DATE" ]] && DATE_ARGS+=(--from-date "$FROM_DATE")
[[ "$TO_DATE" != "all" && -n "$TO_DATE" ]] && DATE_ARGS+=(--to-date "$TO_DATE")

# GATE_ABLATION_SKIP_EXISTING=1 resumes an interrupted run: videos whose metric
# files exist for *every* variant are reused, partial ones are recomputed.
RESUME_ARGS=()
[[ "${GATE_ABLATION_SKIP_EXISTING:-0}" == "1" ]] && RESUME_ARGS+=(--skip-existing)

# Optional visual suffix: point the ablation at visual_embeddings<suffix>.npy
# (e.g. '_siglip') so alternate backends can live alongside the canonical file.
SUFFIX_ARGS=()
[[ -n "${GATE_ABLATION_VISUAL_SUFFIX:-}" ]] && SUFFIX_ARGS+=(--visual-suffix "$GATE_ABLATION_VISUAL_SUFFIX")

# Slurm exposes the shard as a single visible device, so pin to cuda:0 instead
# of the cuda:1 in the config.
"$PY" scripts/gate_ablation_run.py \
    --config "$CONFIG" \
    "${DATE_ARGS[@]}" \
    "${SUFFIX_ARGS[@]}" \
    --device "${GATE_ABLATION_DEVICE:-cuda:0}" \
    --run-tag "$TAG" \
    "${RESUME_ARGS[@]}" \
    --output-dir "$OUTPUT_DIR"

"$PY" scripts/aggregate_gate_ablation.py \
    --output-dir "$OUTPUT_DIR" \
    --latex "$OUTPUT_DIR/table1_gate_ablation.tex" \
    --json "$OUTPUT_DIR/gate_ablation_aggregate.json" \
    | tee "$OUTPUT_DIR/gate_ablation_summary.txt"

echo "Done."
