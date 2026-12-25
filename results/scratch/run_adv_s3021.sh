#!/bin/bash
# Seed 3021 repeat of run_adv.sh. Adversarial generator test: 4-epoch fine-tunes from adaptive_am3_64k epoch 11 (epochs 12-15), fixed mixtures, same
# seed / augmentation / EG3D pool. adv_ft: the hand-made StyleGAN edit categories (sg_pose + sg_age, 0.29) are
# replaced by the online adversarial generator (adv_generator.py). ctrl_ft: the same continuation with sg_pose / sg_age
# (am3) at adaptive_am3_64k's last mixture.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 OPENBLAS_CORETYPE=SkylakeX
COMMON="--epochs 16 --iters 3000 --lr_step 7 --seed 3021 --branch_from results/scratch/adaptive_am3_64k --branch_epoch 11 \
  --eg3d_pool data/eg3dmv_64k_ref --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1"
echo "=== adv_ft_s3021 start $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name adv_ft_s3021 $COMMON --cats general,adv,eg3d --init_p general=.6,adv=.29,eg3d=.11 \
  > results/scratch/adv_ft_s3021.log 2>&1
echo "=== adv_ft_s3021 done (exit $?) $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name ctrl_ft_s3021 $COMMON --cats general,sg_pose,sg_age,eg3d --age_mapper am3 \
  --init_p general=.6,sg_pose=.11,sg_age=.18,eg3d=.11 > results/scratch/ctrl_ft_s3021.log 2>&1
echo "=== ctrl_ft_s3021 done (exit $?) $(date)" >> results/scratch/run_scratch.log
