#!/bin/bash
#SBATCH --job-name=fp8kv-triton-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=bench/slurm/logs/%x-%j.out
#SBATCH --error=bench/slurm/logs/%x-%j.err

# First real GPU check for the fp8-kv-decode project: does vLLM's Triton
# attention backend already avoid the FP8 accumulation-precision bug the
# vLLM blog documents for the FA3/CUDA backend, or does it hit the same
# 91% -> 13% accuracy cliff at long context? Small trial count on purpose --
# this is a yes/no check, not the full sweep. If it says "yes there's a bug
# here too", we come back and run the real sweep with more trials/depths.
#
# gres is pinned to nvidia_h100_nvl specifically, not just gpu:1 -- this
# cluster's `gpu` partition mixes H100 NVL, L40S and RTX Pro 6000 nodes, and
# a plain gpu:1 request can land on any of them. The bug we're chasing is
# Hopper-specific (WGMMA internal accumulator precision), so anything but an
# H100 would silently make the result meaningless. First submission had this
# wrong and would've wasted a GPU-hour on the wrong hardware.

set -euo pipefail
# not "cd $(dirname $0)/../.." -- slurm runs the script from a spool copy,
# so $0 doesn't reliably point at the submitted file. SLURM_SUBMIT_DIR is
# the right way to get back to where `sbatch` was actually invoked from.
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set, was this run outside sbatch?}"

mkdir -p bench/slurm/logs bench/results

if [ ! -d .venv ]; then
    python3.11 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q vllm transformers

echo "=== environment ==="
python -c "import torch, vllm; print('torch', torch.__version__); print('vllm', vllm.__version__); print('cuda available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

MODEL="Qwen/Qwen2.5-7B-Instruct-1M"

echo "=== running triton-backend check ==="
python bench/run_accuracy_sweep.py \
    --model "$MODEL" \
    --kv-cache-dtypes auto fp8 \
    --attention-backend TRITON_ATTN \
    --context-lengths 8192 131072 \
    --depths 0.1 0.5 0.9 \
    --trials-per-cell 3 \
    --output bench/results/triton_backend_check.csv

echo "=== done ==="
cat bench/results/triton_backend_check.csv
