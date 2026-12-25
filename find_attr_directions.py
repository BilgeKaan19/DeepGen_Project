'''
Linear attribute directions in W (InterFaceGAN-style) from labels written by label_attributes.py.

  yaw  : signed head yaw  (used for pose-category re-sampling; CP-LFW / CFP-FP are cross-pose benchmarks)
  age  : apparent age     (used for age-category re-sampling; CA-LFW / AgeDB-30 are cross-age benchmarks)

Ridge regression w -> attribute on 80% of the labelled faces, R^2 on the other 20%. Each direction is
orthogonalised against the other one (conditional manipulation), so moving along yaw changes age as
little as possible and vice versa. Also renders a grid along both directions for a visual check.

    python find_attr_directions.py --dataset data/synth_256k --out results/attr_dirs.npz
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse

import numpy as np
from sklearn.linear_model import RidgeCV


def fit(W, y, ok, seed=0):
    idx = np.where(ok)[0]
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    k = int(0.8 * len(idx))
    tr, te = idx[:k], idx[k:]
    m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(W[tr], y[tr])
    return m, float(m.score(W[te], y[te]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
    p.add_argument('--no_grid', action='store_true')
    p.add_argument('--attrs', default='yaw,age', help="'age' alone for EG3D, whose pose is set by the camera")
    p.add_argument('--stylegan_repo', default=os.path.join(SCRIPT_DIR, 'stylegan3'))
    p.add_argument('--stylegan_pkl', default=os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'))
    args = p.parse_args()

    a = np.load(os.path.join(args.dataset, 'attributes.npz'))
    W = np.load(os.path.join(args.dataset, 'w.npy'), mmap_mode='r')[a['idx']].astype(np.float64)
    ok = (a["ok"] if "yaw" in args.attrs else np.ones(len(a["age"]), bool)) & np.isfinite(a["age"])
    res = {}
    attrs = args.attrs.split(',')
    for name in attrs:
        m, r2 = fit(W, a[name], ok)
        res[name] = (m, r2)
        print(f'{name}: R^2 (held out) = {r2:.3f}, alpha = {m.alpha_:g}')
    beta = {k: res[k][0].coef_ for k in res}
    # Direction = Cov(w, attribute): how w shifts on average when the attribute grows. Unlike the raw
    # regression weights (dominated by low-variance W dimensions that the generator barely uses and the
    # W-range clamp removes), this stays inside the W distribution. Gain is predicted by the regression.
    Wc = W[ok] - W[ok].mean(0)
    unit = {}
    for k in res:
        d = Wc.T @ (a[k][ok] - a[k][ok].mean())
        unit[k] = d / np.linalg.norm(d)
    if attrs == ['age']:
        out = dict(age_dir=unit['age'], age_beta=beta['age'], age_b=res['age'][0].intercept_,
                   age_gain=float(beta['age'].dot(unit['age'])), age_std=float(np.std(a['age'][ok])), age_r2=res['age'][1])
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out, **out)
        print(f'age: {out["age_gain"]:.3f}/unit, std {out["age_std"]:.1f} -> 1.5 std = '
              f'{1.5*out["age_std"]/out["age_gain"]:.2f} W units -> {args.out}')
        return
    # conditional directions: remove the other attribute's direction
    yaw_dir = unit['yaw'] - unit['yaw'].dot(unit['age']) * unit['age']
    age_dir = unit['age'] - unit['age'].dot(unit['yaw']) * unit['yaw']
    yaw_dir /= np.linalg.norm(yaw_dir)
    age_dir /= np.linalg.norm(age_dir)
    out = dict(
        yaw_dir=yaw_dir, age_dir=age_dir, yaw_beta=beta['yaw'], yaw_b=res['yaw'][0].intercept_,
        age_beta=beta['age'], age_b=res['age'][0].intercept_,
        yaw_gain=float(beta['yaw'].dot(yaw_dir)), age_gain=float(beta['age'].dot(age_dir)),   # attribute change per W unit
        yaw_std=float(np.std(a['yaw'][ok])), age_std=float(np.std(a['age'][ok])),
        yaw_r2=res['yaw'][1], age_r2=res['age'][1], cos_yaw_age=float(unit['yaw'].dot(unit['age'])))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(f'cos(yaw, age) = {out["cos_yaw_age"]:.3f}; yaw: {out["yaw_gain"]:.4f}/unit, std {out["yaw_std"]:.3f} '
          f'-> 1.5 std = {1.5*out["yaw_std"]/out["yaw_gain"]:.2f} W units; age: {out["age_gain"]:.3f}/unit, '
          f'std {out["age_std"]:.1f} -> 1.5 std = {1.5*out["age_std"]/out["age_gain"]:.2f} W units  -> {args.out}')

    if args.no_grid:
        return
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.stylegan_utils import load_stylegan, synthesize, WRangeClamp
    dev = torch.device('cuda')
    G = load_stylegan(args.stylegan_repo, args.stylegan_pkl, dev)
    clamp = WRangeClamp(G.mapping, G.z_dim, dev)
    w0 = torch.as_tensor(W[:4], dtype=torch.float32, device=dev)
    rows, labels = [], []
    for name in ('yaw', 'age'):
        d = torch.as_tensor(out[f'{name}_dir'], dtype=torch.float32, device=dev)
        step = 1.5 * out[f'{name}_std'] / out[f'{name}_gain']
        for i in range(4):
            ws = torch.stack([clamp(w0[i:i+1] + t * step * d)[0] for t in (-2, -1, -0.5, 0, 0.5, 1, 2)])
            rows.append(synthesize(G.synthesis, ws.unsqueeze(1).repeat(1, G.num_ws, 1)).cpu())
            labels.append(f'{name}: -2..+2 x (1.5 std), clipped to W range')
    fig, ax = plt.subplots(len(rows), 7, figsize=(9, 1.35 * len(rows)))
    for r, imgs in enumerate(rows):
        for c in range(7):
            ax[r, c].imshow(imgs[c].permute(1, 2, 0).numpy()); ax[r, c].axis('off')
        ax[r, 0].set_title(labels[r], fontsize=6, loc='left')
    fig.tight_layout(pad=0.1)
    g = os.path.splitext(args.out)[0] + '_grid.png'
    fig.savefig(g, dpi=100)
    print('grid ->', g)


if __name__ == '__main__':
    main()
