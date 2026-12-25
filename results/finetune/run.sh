#!/bin/bash
# 5-round benchmark-guided fine-tuning of TinyFaR-A: adaptive arm, then control arm.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== adaptive $(date)"
python -u finetune_rounds.py --arm adaptive --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== control $(date)"
python -u finetune_rounds.py --arm control --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
