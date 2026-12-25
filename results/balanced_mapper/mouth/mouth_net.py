'''Differentiable mouth-opening estimator for the balanced mapper (bm3), trained on synthetic labels only.
Label: MediaPipe inner-lip gap / (eye midpoint -> upper lip) distance (label_mouth.py), yaw-insensitive.
Data: 40k ordinary StyleGAN2 faces (data/synth_256k) + edited faces from the linear / bm1 / bm2 mappers
(edited.npy: aged and turned faces, where the mouth opened). Same CNN as YawNet, at 96 px; flip keeps the label.
Split 90/10 at random (every face is a different identity). Writes mouth_net.pt.
    .venv/bin/python results/balanced_mapper/mouth/mouth_net.py [--device cuda] [--epochs 10]'''
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

RES = 96


class MouthNet(nn.Module):
    '''(B,3,112,112) in [0,1] -> mouth-opening ratio (~0.05 closed, >0.3 wide open)'''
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
        return 0.1 * self.head(self.f(x * 2 - 1).mean((2, 3)))[:, 0] + 0.1


def load(dev):
    ck = torch.load(os.path.join(HERE, 'mouth_net.pt'), map_location='cpu')
    m = MouthNet(); m.load_state_dict(ck['net']); return m.to(dev).eval().requires_grad_(False)


def augment(x):
    B = len(x)
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    pad = F.pad(x, (4, 4, 4, 4), mode='replicate'); i, j = np.random.randint(0, 9, 2); x = pad[:, :, i:i + RES, j:j + RES]
    x = x * (0.7 + 0.6 * torch.rand(B, 1, 1, 1, device=x.device)) + 0.15 * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5)
    g = torch.rand(B, device=x.device) < 0.2
    x = torch.where(g[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)
    if np.random.rand() < 0.2: x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
    return x.clamp(0, 1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda'); p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float, default=2e-3)
    a = p.parse_args(); dev = torch.device(a.device); torch.manual_seed(0); rng = np.random.default_rng(0)

    def small(X):
        out = []
        for s in range(0, len(X), 2000):
            x = torch.from_numpy(np.ascontiguousarray(X[s:s + 2000])).float().div(255)
            out.append((F.interpolate(x, size=RES, mode='bilinear', align_corners=False, antialias=True) * 255).round().byte())
        return torch.cat(out)
    ys = np.load(os.path.join(HERE, 'synth40k.npy')); ye = np.load(os.path.join(HERE, 'edited_lab.npy'))
    Xs = small(np.load(os.path.join(ROOT, 'data', 'synth_256k', 'images.npy'), mmap_mode='r')[:len(ys)])
    Xe = small(np.load(os.path.join(HERE, 'edited.npy'), mmap_mode='r')[:len(ye)])
    X = torch.cat([Xs, Xe]); Y = torch.tensor(np.concatenate([ys, ye])); G = np.array(['synth'] * len(ys) + ['edited'] * len(ye))
    ok = torch.isfinite(Y).numpy(); X, Y, G = X[ok], Y[ok], G[ok]
    TR = rng.random(len(Y)) < 0.9; tri = torch.from_numpy(np.where(TR)[0]); tei = np.where(~TR)[0]
    pw = torch.tensor(np.where(G == 'edited', 2.0, 1.0))[tri]
    print(f'{len(Y)} faces, synth {int((G == "synth").sum())}, edited {int((G == "edited").sum())}; '
          f'label median {Y.median():.3f} p90 {Y.quantile(.9):.3f}', flush=True)
    X = X.to(dev); Y = Y.to(dev)
    net = MouthNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tri) // a.bs; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    @torch.no_grad()
    def evaluate():
        net.eval(); pr = torch.cat([net(X[tei[s:s + 1000]].float().div(255)) for s in range(0, len(tei), 1000)]); net.train()
        y = Y[tei]; out = {}
        for k in ['synth', 'edited']:
            m = torch.from_numpy(G[tei] == k).to(dev); out[f'mae_{k}'] = round((pr[m] - y[m]).abs().mean().item(), 4)
        out['corr'] = round(torch.corrcoef(torch.stack([pr, y]))[0, 1].item(), 4)
        op = y > 0.25; out['mae_open'] = round((pr[op] - y[op]).abs().mean().item(), 4)
        return out

    t0 = time.time()
    for step in range(steps):
        b = tri[torch.multinomial(pw, a.bs, replacement=True)].to(dev)
        loss = F.smooth_l1_loss(net(augment(X[b].float().div(255))) * 10, Y[b] * 10)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (step + 1) % (steps // a.epochs) == 0: print(f'step {step + 1}/{steps} loss {loss.item():.4f}', json.dumps(evaluate()), flush=True)
    r = evaluate(); print('final held-out', json.dumps(r), f'{time.time() - t0:.0f}s')
    torch.save({'net': net.state_dict(), 'eval': r, 'args': vars(a)}, os.path.join(HERE, 'mouth_net.pt'))
