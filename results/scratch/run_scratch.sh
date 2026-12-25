#!/bin/bash
# From-scratch training (TinyFaR-A from its ImageNet init, as the paper), same budget for both arms:
#   14 epochs x 3000 iterations x 2 steps x 128 faces (~10.8M faces, ~26% of the paper's 21 x 7812), lr 1e-3, halved at epoch 7
#   control  : the original algorithm (online StyleGAN2 + cosine-scaled re-sampling, per-image MSE)
#   adaptive : identical epochs 0-1 (branched from the control's epoch-1 checkpoint), then each step-1 sample is
#              plain StyleGAN / StyleGAN yaw edit / age-mapper (am2) edit / SDXL-refined EG3D, edited share ramped
#              in over 3 epochs, plain >= 60%; mixture follows the split-A benchmark gaps each epoch (max +-0.05);
#              augmentation: gray 0.2, low-resolution 0.1, blur 0.1 (teacher sees the same augmented image)
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
COMMON="--epochs 14 --iters 3000 --lr_step 7 --seed 2021"
python -u train_adaptive.py --name control $COMMON --resume > results/scratch/control.log 2>&1 &
CTL=$!
until [ -f results/scratch/control/ckpt_ep1.pt ]; do sleep 60; kill -0 $CTL 2>/dev/null || break; done
# run alongside the control if the GPU has room, otherwise after it
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "control epoch 1 done $(date); free GPU memory ${free} MiB"
[ "$free" -lt 7500 ] && wait $CTL
python -u train_adaptive.py --name adaptive $COMMON --branch_from results/scratch/control --branch_epoch 1 \
  --warmup 2 --ramp 3 --adapt --cats general,sg_pose,sg_age,eg3d --general_min 0.6 --max_step 0.05 \
  --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 > results/scratch/adaptive.log 2>&1
wait $CTL
echo "=== both done $(date)"
