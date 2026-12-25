#!/bin/bash
# Adaptive from-scratch run with the balanced mapper bm3 for sg_pose / sg_age; otherwise as results/scratch/adaptive_am3
# (same branch point, mixture rules, augmentation, seed, 12 epochs). Differences: sg_age targets clipped to source
# age +-35 (bm3's training range), and the EG3D pool is eg3dmv_64k_ref only (the other two pools were deleted).
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 OPENBLAS_CORETYPE=SkylakeX
echo "=== adaptive_bm3 start $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name adaptive_bm3 --epochs 12 --iters 3000 --lr_step 7 --seed 2021 \
  --branch_from results/scratch/control --branch_epoch 1 \
  --warmup 2 --ramp 3 --adapt --cats general,sg_pose,sg_age,eg3d --general_min 0.6 --max_step 0.05 \
  --balanced_mapper bm3 --bal_rel_age 35 --eg3d_pool data/eg3dmv_64k_ref \
  --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 \
  > results/scratch/adaptive_bm3.log 2>&1
echo "=== adaptive_bm3 done (exit $?) $(date)" >> results/scratch/run_scratch.log
