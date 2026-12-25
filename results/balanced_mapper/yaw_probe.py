'''Differentiable yaw estimator for the balanced mapper: a ridge-regression probe on frozen CLIP image features.
Synthetic labels only:
  EG3D raw renders (data/eg3dmv_64k, exact camera yaw) and their SDXL-refined versions (data/eg3dmv_64k_ref, same camera)
  StyleGAN2 faces (data/synth_256k, MediaPipe yaw ratio x calibration from results/verify_dirs/report.json -> degrees)
Every image is also used horizontally flipped with the negated yaw (forces yaw(flip x) = -yaw(x)).
Held-out MAE is reported per domain. Writes results/balanced_mapper/yaw_probe_{b32,b16}.npz (weight, bias, stats).
    .venv/bin/python results/balanced_mapper/yaw_probe.py [--clip b32|b16] [--n 20000] [--device cpu]
'''
import os, sys, json, argparse, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'results', 'age_mapper'))
import numpy as np, torch
from clipvit import load_clip_visual

p = argparse.ArgumentParser()
p.add_argument('--clip', default='b32', choices=['b32', 'b16'])
p.add_argument('--n', type=int, default=20000, help='images per domain')
p.add_argument('--device', default='cpu')
p.add_argument('--ridge', type=float, nargs='+', default=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
a = p.parse_args()
dev = torch.device(a.device); torch.manual_seed(0); rng = np.random.default_rng(0)
v = load_clip_visual(dev) if a.clip == 'b32' else load_clip_visual(dev, '~/.cache/clip/ViT-B-16.pt', patch=16)
D = lambda *s: os.path.join(ROOT, 'data', *s)

# ------------------------------------------------------------------ labelled synthetic images
CAL = json.load(open(os.path.join(ROOT, 'results', 'verify_dirs', 'report.json')))['calib_deg_per_ratio']
sets = {}
pose = np.load(D('eg3dmv_64k', 'pose.npy'))[:, 0]
idx = rng.choice(len(pose), a.n, replace=False); idx.sort()
sets['eg3d_raw'] = (D('eg3dmv_64k', 'images.npy'), idx, np.degrees(pose[idx]))
sets['eg3d_ref'] = (D('eg3dmv_64k_ref', 'images.npy'), idx, np.degrees(pose[idx]))     # same order / cameras as the raw pool
at = np.load(D('synth_256k', 'attributes.npz')); ok = at['ok'].astype(bool)
sel = rng.choice(ok.sum(), min(a.n, ok.sum()), replace=False)
si = at['idx'][ok][sel]; o = np.argsort(si)
sets['stylegan'] = (D('synth_256k', 'images.npy'), si[o], (at['yaw'][ok][sel] * CAL)[o])


@torch.no_grad()
def feats(path, idx):
    X = np.load(path, mmap_mode='r'); out = []
    for s in range(0, len(idx), 256):
        x = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + 256]])).float().div(255).to(dev)
        if x.shape[-1] == 3: x = x.permute(0, 3, 1, 2)
        out.append(torch.cat([v(x), v(x.flip(3))], 1).cpu())
    f = torch.cat(out).numpy(); return f[:, :512], f[:, 512:]


F_, Y, G_ = [], [], []
for k, (path, idx, y) in sets.items():
    t = time.time(); f, ff = feats(path, idx)
    print(f'{k}: {len(idx)} images, yaw {y.min():.0f}..{y.max():.0f} deg, |yaw|>30: {(np.abs(y) > 30).mean() * 100:.1f}%, {time.time() - t:.0f}s', flush=True)
    F_ += [f, ff]; Y += [y, -y]; G_ += [np.full(len(y), k)] * 2
F_, Y, G_ = np.concatenate(F_).astype(np.float64), np.concatenate(Y).astype(np.float64), np.concatenate(G_)
# 80/20 split per original image, so an image and its flip stay in the same fold
tr = np.zeros(len(Y), bool); off = 0
for k, (_, idx, _) in sets.items():
    m = rng.random(len(idx)) < 0.8
    tr[off:off + len(idx)] = m; tr[off + len(idx):off + 2 * len(idx)] = m; off += 2 * len(idx)

mu = F_[tr].mean(0); Xc = F_ - mu; ym = Y[tr].mean()
best = None
for lam in a.ridge:
    n = tr.sum(); A = Xc[tr].T @ Xc[tr] / n + lam * np.eye(512)
    wgt = np.linalg.solve(A, Xc[tr].T @ (Y[tr] - ym) / n)
    pred = Xc @ wgt + ym
    mae = {k: float(np.abs(pred[~tr & (G_ == k)] - Y[~tr & (G_ == k)]).mean()) for k in sets}
    big = ~tr & (np.abs(Y) > 30)
    mae['|yaw|>30'] = float(np.abs(pred[big] - Y[big]).mean())
    r = float(np.corrcoef(pred[~tr], Y[~tr])[0, 1])
    print(f'ridge {lam:g}: held-out MAE ' + '  '.join(f'{k} {v:.2f}' for k, v in mae.items()) + f'  r {r:.4f}', flush=True)
    if best is None or np.mean(list(mae.values())) < best[0]:
        best = (np.mean(list(mae.values())), lam, wgt, mae, r)
_, lam, wgt, mae, r = best
b = float(ym - mu @ wgt)
out = os.path.join(ROOT, 'results', 'balanced_mapper', f'yaw_probe_{a.clip}.npz')
np.savez(out, weight=wgt.astype(np.float32), bias=np.float32(b), ridge=lam, mae=json.dumps(mae), r=r)
print('saved', out, 'ridge', lam, 'MAE', json.dumps({k: round(v, 2) for k, v in mae.items()}), 'r', round(r, 4))
