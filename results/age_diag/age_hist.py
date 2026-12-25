# CLIP apparent age (label_attributes.age_labels) on random samples of each face source -> histogram stats
import sys, os, numpy as np, torch
sys.path.insert(0, os.getcwd())
from label_attributes import age_labels
torch.set_num_threads(32)
srcs = {'casia (real, reference only)': 'data/casia_real', 'stylegan': 'data/synth_256k',
        'eg3d raw': 'data/eg3d_64k', 'eg3d refined': 'data/eg3d_64k_ref', 'stylegan refined': 'data/synth_192k_ref'}
rng = np.random.RandomState(0)
out = {}
for name, d in srcs.items():
    imgs = np.load(os.path.join(d, 'images.npy'), mmap_mode='r')
    idx = np.sort(rng.choice(len(imgs), 6000, replace=False))
    out[name] = age_labels(np.ascontiguousarray(imgs[idx].transpose(0, 2, 3, 1)))
    print(name, 'done', flush=True)
np.savez('results/age_diag/ages.npz', **{k.split(' (')[0].replace(' ', '_'): v for k, v in out.items()})
bins = [0, 13, 20, 30, 40, 50, 60, 100]
print('source            mean  std  ' + ' '.join(f'{bins[i]}-{bins[i+1]}' for i in range(len(bins) - 1)))
for k, v in out.items():
    h = np.histogram(v, bins)[0] / len(v) * 100
    print(f'{k[:16]:16s} {v.mean():5.1f} {v.std():4.1f}  ' + ' '.join(f'{x:5.1f}' for x in h))
