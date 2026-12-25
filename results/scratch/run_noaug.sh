#!/bin/bash
# Ablation: the adaptive run without augmentation (same mixture, schedule, seed and branch point), to separate the
# effect of the generative mixture from the effect of gray / low-res / blur augmentation.
# Stops after epoch 11 (--epochs 12) to match the control, which was stopped there.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
python -u train_adaptive.py --name adaptive_noaug --epochs 12 --iters 3000 --lr_step 7 --seed 2021 \
  --branch_from results/scratch/control --branch_epoch 1 \
  --warmup 2 --ramp 3 --adapt --cats general,sg_pose,sg_age,eg3d --general_min 0.6 --max_step 0.05 \
  > results/scratch/adaptive_noaug.log 2>&1
echo "=== adaptive_noaug done $(date)" >> results/scratch/run_scratch.log
