# CLIP apparent age of the age-walk crops from diag.py; run with .venv-label
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.getcwd()); torch.set_num_threads(32)
from label_attributes import age_labels
c = np.load('results/age_diag/edit_crops.npy'); r = json.load(open('results/age_diag/diag.json'))
ages = age_labels(c.reshape(-1, 112, 112, 3)).reshape(c.shape[0], c.shape[1])
np.save('results/age_diag/edit_ages.npy', ages)
for st, a, row in zip(r['part2']['steps'], ages, r['part2']['rows']):
    print(f'step {st:+d} std: CLIP age {a.mean():5.1f} (p10 {np.percentile(a,10):4.1f}, p90 {np.percentile(a,90):4.1f})  teacher->orig {row["T_to_orig"]:.3f}')
