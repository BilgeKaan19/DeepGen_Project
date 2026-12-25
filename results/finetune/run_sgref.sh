#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== refine $(date)"
.venv-diff/bin/python refine_faces.py refine --src data/synth_256k --stylegan --n 192000 --out data/synth_192k_ref --strength 0.375 --steps 8
echo "=== embed $(date)"
python embed_dataset.py embed --dir data/synth_192k_ref --ref data/synth_256k --teacher_fp16
echo "=== mix $(date)"
python make_mix_dataset.py data/synth_192k_ref:192000 data/eg3d_64k_ref:64000 --out data/mix_sgref192k_eg3dref64k
echo "=== allref $(date)"
python finetune_rounds.py --arm mix --mix_dataset data/mix_sgref192k_eg3dref64k --name allref
echo "=== allref_gray $(date)"
python finetune_rounds.py --arm mix --mix_dataset data/mix_sgref192k_eg3dref64k --gray --name allref_gray
echo "=== done $(date)"
