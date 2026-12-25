'''Differentiable signed-yaw estimator for the balanced mapper: a small CNN trained on synthetic labels only.
(A linear probe on CLIP image embeddings does not work: the embedding is almost flip-invariant, cos(f(x), f(flip x))
= 0.99, so it encodes |yaw| but not its sign; see yaw_probe.py.)
Data (all synthetic):
  EG3D raw renders  data/eg3dmv_64k      exact camera yaw (+-70 deg)
  same, SDXL-refined data/eg3dmv_64k_ref  same cameras
  StyleGAN2 faces   data/synth_256k      MediaPipe yaw ratio x calibration (results/verify_dirs/report.json) -> deg
Augmentation: horizontal flip with negated yaw, shift, colour jitter, grayscale, blur.
Split by identity (EG3D: 4 consecutive views per identity). Writes results/balanced_mapper/yaw_net.pt.
    .venv/bin/python results/balanced_mapper/yaw_net.py [--device cpu] [--epochs 8]
'''
import os, sys, json, time, argparse
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

RES = 64


class YawNet(nn.Module):
    '''(B,3,112,112) in [0,1] -> yaw in degrees (positive = camera yaw sign of EG3D / calibrated MediaPipe)'''
    def __init__(self, c=(32, 64, 128, 256)):
        super().__init__()
        layers, cin = [], 3
        for co in c:
            layers += [nn.Conv2d(cin, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                       nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            cin = co
        self.f = nn.Sequential(*layers); self.head = nn.Linear(cin, 1)

    def forward(self, x01):
        x = F.interpolate(x01, size=RES, mode='bilinear', align_corners=False, antialias=True) if x01.shape[-1] != RES else x01
        return 45. * self.head(self.f(x * 2 - 1).mean((2, 3)))[:, 0]


def load(dev):
    ck = torch.load(os.environ.get('YAW_NET', os.path.join(ROOT, 'results', 'balanced_mapper', 'yaw_net.pt')), map_location='cpu')
    m = YawNet(); m.load_state_dict(ck['net']); return m.to(dev).eval().requires_grad_(False)


def augment(x, y):
    B = len(x)
    flip = torch.rand(B) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x); y = torch.where(flip, -y, y)
    pad = F.pad(x, (4, 4, 4, 4), mode='replicate'); i, j = np.random.randint(0, 9, 2); x = pad[:, :, i:i + RES, j:j + RES]
    x = x * (0.7 + 0.6 * torch.rand(B, 1, 1, 1)) + 0.15 * (torch.rand(B, 3, 1, 1) - 0.5)
    g = torch.rand(B) < 0.2
    x = torch.where(g[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)
    if np.random.rand() < 0.2: x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
    return x.clamp(0, 1), y


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu'); p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--n_eg3d', type=int, default=64000)
    a = p.parse_args()
    dev = torch.device(a.device); torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(os.cpu_count())
    D = lambda *s: os.path.join(ROOT, 'data', *s)
    CAL = json.load(open(os.path.join(ROOT, 'results', 'verify_dirs', 'report.json')))['calib_deg_per_ratio']

    def small(path, idx):
        X = np.load(path, mmap_mode='r'); out = []
        for s in range(0, len(idx), 2000):
            x = torch.from_numpy(np.ascontiguousarray(X[idx[s:s + 2000]])).float().div(255)
            out.append((F.interpolate(x, size=RES, mode='bilinear', align_corners=False, antialias=True) * 255).round().byte())
        return torch.cat(out)

    t0 = time.time(); Xs, Ys, Gs, Tr = [], [], [], []
    pose = np.degrees(np.load(D('eg3dmv_64k', 'pose.npy'))[:, 0]); idx = np.arange(min(a.n_eg3d, len(pose)))
    tr_id = rng.random(len(pose) // 4 + 1) < 0.9
    for k in ['eg3dmv_64k', 'eg3dmv_64k_ref']:
        Xs.append(small(D(k, 'images.npy'), idx)); Ys.append(pose[idx]); Gs += [k] * len(idx); Tr.append(tr_id[idx // 4])
    at = np.load(D('synth_256k', 'attributes.npz')); ok = at['ok'].astype(bool); si = at['idx'][ok]; o = np.argsort(si)
    Xs.append(small(D('synth_256k', 'images.npy'), si[o])); Ys.append((at['yaw'][ok] * CAL)[o]); Gs += ['stylegan'] * ok.sum()
    Tr.append(rng.random(ok.sum()) < 0.9)
    X = torch.cat(Xs); Y = torch.tensor(np.concatenate(Ys), dtype=torch.float32); G = np.array(Gs); TR = np.concatenate(Tr)
    print(f'loaded {len(X)} faces ({ {k: int((G == k).sum()) for k in np.unique(G)} }) in {time.time() - t0:.0f}s', flush=True)
    w_dom = {k: 1.0 for k in np.unique(G)}; w_dom['stylegan'] = 2.0     # StyleGAN is the deployment domain: sample it more
    pw = torch.tensor([w_dom[g] for g in G])[torch.from_numpy(TR)]
    tri = torch.from_numpy(np.where(TR)[0]); tei = np.where(~TR)[0]

    net = YawNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tri) // a.bs; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    @torch.no_grad()
    def evaluate():
        net.eval(); pr = []
        for s in range(0, len(tei), 1000):
            pr.append(net(X[tei[s:s + 1000]].float().div(255).to(dev)).cpu())
        net.train(); pr = torch.cat(pr); y = Y[tei]; out = {}
        for k in np.unique(G):
            m = torch.from_numpy(G[tei] == k); out[k] = round((pr[m] - y[m]).abs().mean().item(), 2)
        big = y.abs() > 30; out['|yaw|>30'] = round((pr[big] - y[big]).abs().mean().item(), 2)
        out['sign_acc|yaw|>10'] = round(((pr.sign() == y.sign()) | (y.abs() <= 10)).float()[y.abs() > 10].mean().item(), 4)
        return out

    t0 = time.time()
    for step in range(steps):
        b = tri[torch.multinomial(pw, a.bs, replacement=True)]
        x, y = augment(X[b].float().div(255), Y[b])
        loss = F.smooth_l1_loss(net(x.to(dev)) / 10, y.to(dev) / 10)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (step + 1) % 200 == 0: print(f'step {step + 1}/{steps} loss {loss.item():.4f} {(time.time() - t0) / (step + 1):.2f}s/step', flush=True)
        if (step + 1) % (steps // a.epochs) == 0: print('held-out MAE (deg)', json.dumps(evaluate()), flush=True)
    r = evaluate(); print('final held-out MAE (deg)', json.dumps(r))
    torch.save({'net': net.state_dict(), 'mae': r, 'args': vars(a)}, os.path.join(ROOT, 'results', 'balanced_mapper', 'yaw_net.pt'))
    print('saved results/balanced_mapper/yaw_net.pt')
