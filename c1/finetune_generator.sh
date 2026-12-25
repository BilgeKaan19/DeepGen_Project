#!/bin/bash
# Fine-tune StyleGAN2-FFHQ-256 on the re-balanced FFHQ + LPFF archive (Sec. III-F of the report).
# usage: bash c1/finetune_generator.sh datasets/processed/balanced_256.zip training-runs/full
# Needs NVlabs stylegan3 in ./stylegan3 and stylegan2-ffhq-256x256.pkl in this folder.
cd "$(dirname "$0")/.."
python stylegan3/train.py --cfg=stylegan2 --data="$1" --outdir="$2" --resume=stylegan2-ffhq-256x256.pkl \
  --gpus=1 --batch=16 --batch-gpu=4 --gamma=1 --freezed=10 --cbase=16384 --map-depth=8 --glr=0.002 --dlr=0.002 \
  --kimg=1000 --tick=4 --snap=5 --metrics=none --seed=2021 ${@:3}
