#!/bin/bash
# 5 rounds: control re-sampling + random-grayscale augmentation (p=0.2), same seeds/data/start as the other arms.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== gray $(date)"
python -u finetune_rounds.py --arm gray --rounds 5 --gray_prob 0.2 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
