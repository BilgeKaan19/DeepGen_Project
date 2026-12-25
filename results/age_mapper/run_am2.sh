#!/bin/bash
# Age mappers am1 (first version) and am2 (background + colour losses, ages up to 85).
cd "$(dirname "$0")/../.."
source .venv/bin/activate
python -u age_mapper.py train --name am1 --steps 8000
python -u age_mapper.py train --name am2 --steps 8000 --l_bg 5 --l_chroma 20 --prompts v2 --age_hi 85 --dmax_up 55
python -u age_mapper.py eval --name am2
