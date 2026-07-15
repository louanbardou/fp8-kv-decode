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

# no internet on compute nodes -- this isn't optional. Without these, vllm
# tries to phone home to stats.vllm.ai and huggingface_hub/transformers try
# to hit the Hub API to check the local model cache is up to date, even
# though the model is already sitting right here on disk. Found out the
# hard way that "the files are local" doesn't mean "it won't try the network".
export VLLM_NO_USAGE_STATS=1
export VLLM_DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# compute nodes on this cluster have no outbound internet at all (confirmed
# the hard way -- pip install from PyPI just hangs on "Network is unreachable").
# wheels/ is a local mirror I built on my laptop (which does have internet)
# and rsynced over: pip download --platform manylinux_2_28/2_31/2_34_x86_64
# etc for every glibc tag this cluster's Rocky/RHEL9 (glibc 2.34) can run,
# --python-version 311, --only-binary=:all:. Several packages needed to be
# named explicitly instead of via extras (blake3, llguidance, the whole
# cuda-toolkit[cublas,cusolver,...] cluster) because their PEP 508 markers
# like `sys_platform == "linux"` get evaluated against MY laptop (darwin)
# during a cross-platform pip download, not the target -- so extras-gated
# deps silently vanish unless named directly on the command line.
if [ ! -d .venv ]; then
    python3.11 -m venv .venv
fi
source .venv/bin/activate
pip install -q --no-index --find-links=wheels/ --upgrade pip
pip install -q --no-index --find-links=wheels/ vllm==0.25.1 transformers

echo "=== environment ==="
python -c "import torch, vllm; print('torch', torch.__version__); print('vllm', vllm.__version__); print('cuda available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# local path, not the HF hub id -- no internet to resolve "Qwen/..." on the
# compute node, so the weights were downloaded on my laptop and rsynced here.
MODEL="models/Qwen2.5-7B-Instruct-1M"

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
