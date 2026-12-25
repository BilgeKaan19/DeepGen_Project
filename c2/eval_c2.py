'''Independent check of a C2 snapshot. None of these judges is used by the C2 training losses:
  yaw : MediaPipe (.venv-label, calibrated ratio), stops working near profile, so the detection rate is reported too
  age : CLIP ViT-B/16
  id  : IResNet-100 cosine (the distillation teacher, evaluation only), same z vs different z
  KID : torchvision Inception pool features against rebalanced real faces; the source generator is scored the same way
Caveat: with bootstrap labels (CLIP ViT-B/32 age) the B/16 judge is only a related model, not a fully independent one.
    python c2/eval_c2.py --snap results/c2/c2a/snap_0100.pkl [--n 200]
'''
import os, sys, json, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE):
    if q not in sys.path: sys.path.insert(0, q)
import numpy as np, torch, torch.nn.functional as F
from cond import load_c2, load_src, encode_c
from data import FaceData, to01
from src.Crop import Crop_and_resize
YAWS, AGES = (-60, -40, -20, 0, 20, 40, 60), (8, 25, 45, 70)
CAL = json.load(open(os.path.join(ROOT, 'results', 'verify_dirs', 'report.json')))['calib_deg_per_ratio']


def mp_yaw(x01):
    with tempfile.TemporaryDirectory() as t:
        np.save(t + '/x.npy', (x01.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy())
        code = f"import sys,numpy as np;sys.path.insert(0,{ROOT!r});from multiprocessing import Pool;from label_attributes import pose_labels\n" \
               f"def f(x): return pose_labels(x,True)[0]\nif __name__=='__main__':\n X=np.load({t!r}+'/x.npy')\n with Pool(16) as p: np.save({t!r}+'/y.npy',np.concatenate(p.map(f,np.array_split(X,32))))\n"
        open(t + '/r.py', 'w').write(code)
        subprocess.run([os.path.join(ROOT, '.venv-label', 'bin', 'python'), t + '/r.py'], check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        return np.load(t + '/y.npy') * CAL


def kid(a, b, m=1000, k=30):
    rng = np.random.default_rng(0); o = []
    for _ in range(k):
        x, y = a[rng.choice(len(a), m, False)], b[rng.choice(len(b), m, False)]; d = x.shape[1]
        f = lambda u, v: (u @ v.T / d + 1) ** 3
        kx, ky = f(x, x), f(y, y); o.append(((kx.sum() - kx.trace()) + (ky.sum() - ky.trace())) / (m * (m - 1)) - 2 * f(x, y).mean())
    return round(float(torch.stack(o).mean()) * 1000, 2)


@torch.no_grad()
def main(a):
    from age_mapper import ClipAge2
    from eg3d_faces import teacher
    from torchvision.models import inception_v3
    dev = torch.device('cuda'); G = load_c2(a.snap, dev); g = torch.Generator().manual_seed(123); z = torch.randn(a.n, 512, generator=g).to(dev)
    T, B16 = teacher(dev), ClipAge2(dev)
    I = inception_v3(weights='IMAGENET1K_V1', transform_input=False).to(dev).eval(); I.fc = torch.nn.Identity()
    feat = lambda x: I(F.interpolate(x, size=299, mode='bilinear', align_corners=False, antialias=True) * 2 - 1).double()
    gen = lambda G, z, c: (G(z, c, noise_mode='const').float().clamp(-1, 1) + 1) / 2
    R, crops = {}, []
    for y in YAWS:
        for g_ in AGES:
            for s in range(0, a.n, 25):
                q = z[s:s + 25]; crops.append(Crop_and_resize(gen(G, q, encode_c(torch.full((len(q),), float(y), device=dev), torch.full((len(q),), float(g_), device=dev)))).cpu())
    X = torch.cat(crops); my = mp_yaw(X); ag, em = [], []
    for s in range(0, len(X), 100):
        x = X[s:s + 100].to(dev); ag.append(B16(x).cpu())
        with torch.autocast('cuda', dtype=torch.float16): em.append(F.normalize(T.transform(x * 255).float(), dim=1).cpu())
    shape = (len(YAWS), len(AGES), a.n); my, ag = my.reshape(shape), torch.cat(ag).numpy().reshape(shape); em = torch.cat(em).view(*shape, 512)
    R['yaw_got'] = {y: [round(float(np.nanmean(my[i])), 1), 'det %.2f' % np.isfinite(my[i]).mean()] for i, y in enumerate(YAWS)}
    R['age_got'] = {g_: round(float(ag[:, j].mean()), 1) for j, g_ in enumerate(AGES)}
    R['id_diff_note'] = 'source G 0.026, real FFHQ 0.012 (teacher)'
    ref = em[YAWS.index(0), AGES.index(25)]
    R['id_same_vs_yaw(age25)'] = {y: round(float((em[i, 1] * ref).sum(-1).mean()), 3) for i, y in enumerate(YAWS)}
    R['id_same_vs_age(yaw0)'] = {g_: round(float((em[3, j] * ref).sum(-1).mean()), 3) for j, g_ in enumerate(AGES)}
    C = ref @ ref.T; off = C[~torch.eye(a.n, dtype=torch.bool)]; R['id_diff_mean'] = round(float(off.mean()), 3); R['id_diff_>0.3'] = round(float((off > .3).float().mean()), 4)
    D = FaceData(a.data, seed=5); real, fake, base = [], [], []; S = load_src()['G_ema'].to(dev).eval()
    for s in range(0, a.n_kid, 50):
        x, _, _ = D.batch(50); real.append(feat(to01(x, dev))); y, h = D.labels(50); q = torch.randn(50, 512, generator=g).to(dev)
        fake.append(feat(gen(G, q, encode_c(y.to(dev), h.to(dev))))); base.append(feat(gen(S, q, None)))
    real, fake, base = map(torch.cat, (real, fake, base)); R['KIDx1000'] = dict(c2=kid(fake, real), source_G=kid(base, real))
    print(json.dumps(R, indent=1)); json.dump(R, open(a.snap.replace('.pkl', '_eval.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--snap', required=True); p.add_argument('--data', default=os.path.join(ROOT, 'data', 'ffhq256'))
    p.add_argument('--n', type=int, default=200); p.add_argument('--n_kid', type=int, default=5000); main(p.parse_args())
