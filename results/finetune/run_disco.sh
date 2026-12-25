#!/bin/bash
# DiscoFaceGAN as the pose source: 192k StyleGAN + 64k DiscoFaceGAN (yaw U(+-70), 3D-landmark alignment) = 25%;
# compare with the same mix using raw EG3D (results/finetune/mix).
set -e -o pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== generate $(date)"
.venv-tf/bin/python disco_faces.py generate --n 64000 --out data/disco_64k --seed 0 --bs 64 2>&1 | grep --line-buffered -E "img/s|faces|Error|Traceback"
echo "=== crop $(date)"
python disco_faces.py crop --dir data/disco_64k --teacher_fp16
echo "=== mix $(date)"
python make_mix_dataset.py --out data/mix_sg192k_disco64k data/synth_256k:192000 data/disco_64k:64000
echo "=== mix25_disco $(date)"
python -u finetune_rounds.py --arm mix --name mix25_disco --mix_dataset data/mix_sg192k_disco64k 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
