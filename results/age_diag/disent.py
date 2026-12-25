'''
Disentangled age directions in StyleGAN W (InterFaceGAN conditional manipulation, multi-attribute, + layer-wise).
Fits linear directions for glasses / male / beard / bald / smile (CLIP labels from clip_attrs.py label),
projects the age direction onto their orthogonal complement (and yaw's), optionally edits only some
synthesis layers (W+), renders age walks and measures identity drift. CLIP age/attributes of the edited
faces come from clip_attrs.py eval; report.py combines.
    .venv/bin/python results/age_diag/disent.py
'''
import os, sys, json
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from sklearn.linear_model import RidgeCV
from disco_finetune import iresnet, embed
from src.stylegan_utils import load_stylegan, Crop_and_resize

OUT = 'results/age_diag'; dev = 'cuda'
ad = np.load('results/attr_dirs.npz')
a = np.load('data/synth_256k/attributes.npz'); x = np.load(f'{OUT}/attrs_extra.npz')
W = np.load('data/synth_256k/w.npy', mmap_mode='r')
idx = x['idx']; ok = dict(zip(a['idx'], a['ok'])); m = np.array([ok[i] for i in idx])
Wl = np.asarray(W[idx[m]], dtype=np.float64)
unit = lambda v: v / np.linalg.norm(v)
# Semantic direction of each attribute = Cov(w, attribute) (the data direction, as find_attr_directions.py
# builds the base age direction; it stays inside the W distribution). InterFaceGAN conditional manipulation:
# project the age direction onto the orthogonal complement of the other attributes' directions.
unit = lambda v: v / np.linalg.norm(v)
ya = np.load('data/synth_256k/attributes.npz'); yd = dict(zip(ya['idx'], ya['yaw'])); aa = dict(zip(ya['idx'], ya['age']))
targets = {k: np.log(np.clip(x[k][m], .01, .99) / (1 - np.clip(x[k][m], .01, .99))) for k in ['glasses', 'male', 'beard', 'bald', 'smile']}
targets['yaw'] = np.array([yd[i] for i in idx[m]]); targets['age'] = np.array([aa[i] for i in idx[m]])
Wc = Wl - Wl.mean(0)
dirs = {k: unit(Wc.T @ (y - y.mean())) for k, y in targets.items()}
info = {k: {'cos_with_age': round(float(dirs['age'] @ dirs[k]), 3)} for k in dirs}
print('attribute directions (Cov):', json.dumps(info), flush=True)


def orth(keys):
    v = dirs['age']
    if keys:
        N = np.stack([dirs[k] for k in keys], 1); v = v - N @ np.linalg.lstsq(N, v, rcond=None)[0]
    return unit(v)


ALL = ['yaw', 'glasses', 'male', 'beard', 'bald', 'smile']
L = 14
VARIANTS = {                     # name: (W direction, layers)
    'base (yaw-orth)': (unit(ad['age_dir']), range(L)),
    'orth all attrs': (orth(ALL), range(L)),
    'orth, keep bald': (orth([k for k in ALL if k != 'bald']), range(L)),
    'orth, layers 4-13': (orth(ALL), range(4, L)),
    'orth, layers 6-13': (orth(ALL), range(6, L)),
    'orth, layers 4-9': (orth(ALL), range(4, 10)),
}
STEPS = [-3, -2, -1, 0, 1, 2, 3, 4]
N = 400
age_std = float(ad['age_std'])
G = load_stylegan('stylegan3', 'stylegan2-ffhq-256x256.pkl', dev, ref_ops=True)
T = iresnet('iresnet100', dev); T50 = iresnet('iresnet50', dev)
w0 = torch.from_numpy(np.asarray(W[-N:]).copy()).to(dev)
crops = np.zeros((len(VARIANTS), len(STEPS), N, 112, 112, 3), np.uint8)
res = {'attr_info': info, 'steps': STEPS, 'variants': {}}
z = STEPS.index(0)
for vi, (name, (d, layers)) in enumerate(VARIANTS.items()):
    gain = float(ad['age_beta'] @ d)               # regression-predicted years per W unit (all layers)
    step = 2.35                                    # W units per step, as the base walk (actual age change from CLIP)
    mask = torch.zeros(L, 1, device=dev); mask[list(layers)] = 1
    dt = torch.tensor(d, dtype=torch.float32, device=dev)   # back to W
    E = {n: np.zeros((len(STEPS), N, 512), np.float32) for n in ['T', 'T50']}
    with torch.no_grad():
        for si, st in enumerate(STEPS):
            for s in range(0, N, 50):
                w = w0[s:s + 50, None].repeat(1, L, 1) + st * step * mask * dt
                img = (G.synthesis(w, noise_mode='const').clamp(-1, 1) + 1) / 2
                c = (Crop_and_resize(img) * 255).round().clamp(0, 255)
                crops[vi, si, s:s + 50] = c.permute(0, 2, 3, 1).byte().cpu().numpy()
                E['T'][si, s:s + 50] = embed(T, c).cpu().numpy()
                E['T50'][si, s:s + 50] = embed(T50, c).cpu().numpy()
    rows = [{'step': st, 'T': round(float((E['T'][si] * E['T'][z]).sum(1).mean()), 4),
             'T50': round(float((E['T50'][si] * E['T50'][z]).sum(1).mean()), 4)} for si, st in enumerate(STEPS)]
    res['variants'][name] = {'gain_y_per_unit': round(gain, 3), 'w_units_per_step': round(step, 3),
                             'layers': [min(layers), max(layers)], 'rows': rows}
    print(name, f'gain {gain:.2f} y/unit, step {step:.2f}', ' '.join(f'{r["step"]:+d}:{r["T"]:.2f}' for r in rows), flush=True)
np.save(f'{OUT}/disent_crops.npy', crops)
json.dump(res, open(f'{OUT}/disent.json', 'w'), indent=1)
from PIL import Image
for vi, name in enumerate(VARIANTS):
    g = crops[vi, :, :6].transpose(1, 2, 0, 3, 4).reshape(6 * 112, len(STEPS) * 112, 3)
    Image.fromarray(g).save(f'{OUT}/disent_walk_{vi}.png')
print('saved', flush=True)
