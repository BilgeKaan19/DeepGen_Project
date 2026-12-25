#!/bin/bash
# Diffusion-refined EG3D faces (SDXL-Turbo img2img, 8 steps x 0.375, neutral prompts) mixed 25% into StyleGAN data;
# compare with the unrefined 25% EG3D mix (results/finetune/mix).
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate   # PATH (ninja, CUDA) for the EG3D plugins; refine uses .venv-diff explicitly
echo "=== render512 $(date)"
[ -f data/eg3d_64k_r512/lmk512.npy ] || .venv/bin/python -u eg3d_faces.py render512 --src data/eg3d_64k --out data/eg3d_64k_r512 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== refine $(date)"
grep -q '"done": 64000' data/eg3d_64k_ref/refine_progress.json 2>/dev/null || .venv-diff/bin/python -u refine_faces.py refine --src data/eg3d_64k --r512 data/eg3d_64k_r512 --out data/eg3d_64k_ref 2>&1 | grep --line-buffered -E "img/s|refined|Error|Traceback" || exit 1
echo "=== embed $(date)"
[ -f data/eg3d_64k_ref/meta.json ] || .venv/bin/python -u embed_dataset.py embed --dir data/eg3d_64k_ref --ref data/eg3d_64k --teacher_fp16 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg192k_eg3dref64k/meta.json ] || .venv/bin/python -u make_mix_dataset.py --out data/mix_sg192k_eg3dref64k data/synth_256k:192000 data/eg3d_64k_ref:64000 || exit 1
echo "=== mix25_ref $(date)"
python -u finetune_rounds.py --arm mix --name mix25_ref --mix_dataset data/mix_sg192k_eg3dref64k --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
