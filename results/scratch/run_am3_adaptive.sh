#!/bin/bash
# Adaptive from-scratch run with age mapper am3 instead of am2; everything else identical to results/scratch/adaptive
# (same branch point, mixture rules, augmentation, seed). Stops after epoch 11 to match the control / no-aug runs.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
echo "=== adaptive_am3 start $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name adaptive_am3 --epochs 12 --iters 3000 --lr_step 7 --seed 2021 \
  --branch_from results/scratch/control --branch_epoch 1 \
  --warmup 2 --ramp 3 --adapt --cats general,sg_pose,sg_age,eg3d --general_min 0.6 --max_step 0.05 \
  --age_mapper am3 --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 \
  > results/scratch/adaptive_am3.log 2>&1
echo "=== adaptive_am3 done $(date)" >> results/scratch/run_scratch.log
