#!/bin/bash
# Dose test: 50% EG3D (128k) + 50% StyleGAN (128k), static, 5 rounds -> results/finetune/mix50
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== eg3d generate b $(date)"
[ -f data/eg3d_64k_b/meta.json ] || python -u eg3d_faces.py generate --n 64000 --out data/eg3d_64k_b --teacher_fp16 --psi 1.0 --seed 1 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg128k_eg3d128k/meta.json ] || python -u make_mix_dataset.py --out data/mix_sg128k_eg3d128k data/synth_256k:128000 data/eg3d_64k:64000 data/eg3d_64k_b:64000 || exit 1
echo "=== mix50 $(date)"
python -u finetune_rounds.py --arm mix --name mix50 --mix_dataset data/mix_sg128k_eg3d128k --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
