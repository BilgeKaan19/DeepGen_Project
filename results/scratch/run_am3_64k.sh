#!/bin/bash
# Control for adaptive_bm3: adaptive_am3 exactly (run_am3_adaptive.sh) but with the same EG3D pool as adaptive_bm3
# (eg3dmv_64k_ref only), so bm3 vs am3 differs only in the StyleGAN pose / age generator.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 OPENBLAS_CORETYPE=SkylakeX
echo "=== adaptive_am3_64k start $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name adaptive_am3_64k --epochs 12 --iters 3000 --lr_step 7 --seed 2021 \
  --branch_from results/scratch/control --branch_epoch 1 \
  --warmup 2 --ramp 3 --adapt --cats general,sg_pose,sg_age,eg3d --general_min 0.6 --max_step 0.05 \
  --age_mapper am3 --eg3d_pool data/eg3dmv_64k_ref --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 \
  > results/scratch/adaptive_am3_64k.log 2>&1
echo "=== adaptive_am3_64k done (exit $?) $(date)" >> results/scratch/run_scratch.log
