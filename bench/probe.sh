#!/bin/bash
#SBATCH --job-name=wmp-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/probe_%j.log
#SBATCH --error=bench/probe_%j.log
#
# Phase 0b: measure candidate world models on real transitions.
#
# Models are run smallest-first and each one is a separate python process, so a
# download failure or an OOM on the largest candidate still leaves the smaller
# results on disk. A single process holding three models would lose everything.

set -u
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONPATH="$(pwd)/src"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
# The compute nodes have no route to the internet -- only the login node does.
# Without these, transformers tries to reach the hub for metadata even when
# every weight is already cached, and dies on DNS resolution.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== node $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Overridable so a second job can pick up a model whose weights finished
# staging after this one was submitted.
MODELS=(${WMP_MODELS:-"Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-7B-Instruct"})

for model in "${MODELS[@]}"; do
  slug="${model##*/}"
  echo ""
  echo "=== ${model} ==="
  python3 bench/probe.py \
    --backend hf \
    --models "${model}" \
    --view-styles ${WMP_VIEW_STYLES:-grid} \
    --reasoning ${WMP_REASONING:-0} \
    --max-tokens ${WMP_MAX_TOKENS:-128} \
    --worlds 20 \
    --per-event-cap 40 \
    --batch 16 \
    --out "runs/probe_${slug}${WMP_TAG:-}.json"
  echo "=== ${model} exit=$? ==="
done

echo ""
echo "=== finished $(date) ==="
