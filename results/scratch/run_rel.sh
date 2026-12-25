#!/bin/bash
# Adversary + relational KD. Same 4-epoch fine-tunes as run_adv.sh (from adaptive_am3_64k epoch 11, epochs 12-15, seed 2021),
# with --l_rel 30 (student/teacher in-batch cosine-similarity matrices matched; ~40% of the embedding MSE at the start).
# Gives a 2x2 with adv_ft / ctrl_ft: adversary on/off x relational loss on/off.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 OPENBLAS_CORETYPE=SkylakeX
COMMON="--epochs 16 --iters 3000 --lr_step 7 --seed 2021 --branch_from results/scratch/adaptive_am3_64k --branch_epoch 11 \
  --eg3d_pool data/eg3dmv_64k_ref --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 --l_rel 30"
echo "=== adv_rel_ft start $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name adv_rel_ft $COMMON --cats general,adv,eg3d --init_p general=.6,adv=.29,eg3d=.11 \
  > results/scratch/adv_rel_ft.log 2>&1
echo "=== adv_rel_ft done (exit $?) $(date)" >> results/scratch/run_scratch.log
python -u train_adaptive.py --name ctrl_rel_ft $COMMON --cats general,sg_pose,sg_age,eg3d --age_mapper am3 \
  --init_p general=.6,sg_pose=.11,sg_age=.18,eg3d=.11 > results/scratch/ctrl_rel_ft.log 2>&1
echo "=== ctrl_rel_ft done (exit $?) $(date)" >> results/scratch/run_scratch.log
