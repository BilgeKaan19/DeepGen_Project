#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT/synthdistill/stylegan3"

python train.py \
    --outdir="$ROOT/stylegan_finetuning/training-runs/${RUN_GROUP:-full}" \
    --cfg=stylegan2 \
    --data="$ROOT/stylegan_finetuning/datasets/processed/balanced_256.zip" \
    --resume="$ROOT/synthdistill/stylegan2-ffhq-256x256.pkl" \
    --gpus=1 \
    --batch=16 \
    --batch-gpu=4 \
    --cbase=16384 \
    --cmax=512 \
    --gamma=1 \
    --aug=ada \
    --target=0.6 \
    --freezed=10 \
    --kimg="${KIMG:-1000}" \
    --tick=4 \
    --snap=5 \
    --seed=2021 \
    --metrics=none \
    "$@"
