#!/bin/bash
set -o pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== mix25_ref_gray $(date)"
python finetune_rounds.py --arm mix --mix_dataset data/mix_sg192k_eg3dref64k --gray --name mix25_ref_gray
echo "=== done $(date)"
