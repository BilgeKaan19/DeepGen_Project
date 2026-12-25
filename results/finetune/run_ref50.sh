#!/bin/bash
# Dose test with REFINED EG3D: 128k StyleGAN + 64k refined EG3D (seed 0) + 64k refined EG3D (seed 1) = 50% refined EG3D;
# compare with mix25_ref(_gray) and the unrefined mix50.
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
echo "=== render512 $(date)"
[ -f data/eg3d_64k_b_r512/lmk512.npy ] || .venv/bin/python -u eg3d_faces.py render512 --src data/eg3d_64k_b --out data/eg3d_64k_b_r512 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== refine $(date)"
grep -q '"done": 64000' data/eg3d_64k_b_ref/refine_progress.json 2>/dev/null || .venv-diff/bin/python -u refine_faces.py refine --src data/eg3d_64k_b --r512 data/eg3d_64k_b_r512 --out data/eg3d_64k_b_ref --seed 1 2>&1 | grep --line-buffered -E "img/s|refined|Error|Traceback" || exit 1
echo "=== embed $(date)"
[ -f data/eg3d_64k_b_ref/meta.json ] || .venv/bin/python -u embed_dataset.py embed --dir data/eg3d_64k_b_ref --ref data/eg3d_64k_b --teacher_fp16 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg128k_eg3dref128k/meta.json ] || .venv/bin/python -u make_mix_dataset.py --out data/mix_sg128k_eg3dref128k data/synth_256k:128000 data/eg3d_64k_ref:64000 data/eg3d_64k_b_ref:64000 || exit 1
echo "=== mix50_ref_gray $(date)"
python -u finetune_rounds.py --arm mix --gray --name mix50_ref_gray --mix_dataset data/mix_sg128k_eg3dref128k 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]" || exit 1
echo "=== mix50_ref $(date)"
python -u finetune_rounds.py --arm mix --name mix50_ref --mix_dataset data/mix_sg128k_eg3dref128k 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
