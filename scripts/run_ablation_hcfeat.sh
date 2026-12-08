#!/bin/bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${CONDA_ENV:-stegfusionnet}
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -u run_ablation_hcfeat.py
