'''C2 generator terms on groups of the same z at different (yaw, age):
  attr : smooth-L1 of the frozen AttrNet's yaw / age against the requested values
  band : same z -> cosine of the loss-FR embeddings must lie in [lo, hi]; lo / hi depend on the two poses and the age gap
  rep  : different z -> hinge max(0, cos - 0.3) on the most similar other person (batch + memory bank)
  mean : different z -> mean cos inside the batch, switched on while its running average is above 0.02 (level of real FFHQ
         faces). Without it the average similarity of different people doubled within 60 kimg. Never compare with the
         memory bank here: the generator then satisfies the loss by drifting away from its own older faces
The loss FR is IResNet-50, never the distillation teacher (IResNet-100).

Pose part of the band = 10% / 90% quantile of cos(IResNet-50) between two views of the same EG3D identity
(data/eg3dmv_64k), per pair of |yaw| bins: a head seen from two cameras is the same person by construction, so it says how
far the embedding moves with pose alone. Age part: lo x (1 - .45 t), hi x (1 - .15 t), t = min(1, |d_age| / 40), from
the ~0.45 cosine SAM reports for real people across ages.
'''
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for q in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if q not in sys.path: sys.path.insert(0, q)
import numpy as np, torch, torch.nn.functional as F
from src.Crop import Crop_and_resize
import attr_net
YB = 15.                                                                    # |yaw| bin width of the band table


def embed(net, x01):
    '''FP16 without gradients; FP32 with (small gradients underflow in FP16, and torch 1.13 has no BF16 PReLU)'''
    with torch.autocast('cuda', dtype=torch.float16, enabled=not x01.requires_grad): e = net((x01 * 255 - 127.5) / 128)
    return F.normalize(e.float(), dim=1)


@torch.no_grad()
def band_table(net, dev, path, n=32000):
    if os.path.exists(path): d = json.load(open(path)); return torch.tensor(d['lo'], device=dev), torch.tensor(d['hi'], device=dev)
    X = np.load(os.path.join(ROOT, 'data', 'eg3dmv_64k', 'images.npy'), mmap_mode='r'); n = min(n, len(X)) // 4 * 4
    yaw = np.degrees(np.load(os.path.join(ROOT, 'data', 'eg3dmv_64k', 'pose.npy'))[:n, 0])
    E = torch.cat([embed(net, torch.from_numpy(X[s:s + 256].copy()).to(dev).float() / 255) for s in range(0, n, 256)]).view(-1, 4, 512)
    C = (E @ E.transpose(1, 2)).cpu().numpy(); b = np.minimum(np.abs(yaw) // YB, 4).astype(int).reshape(-1, 4)
    lo, hi, cnt = np.zeros((5, 5)), np.zeros((5, 5)), np.zeros((5, 5), int)
    i, j = np.triu_indices(4, 1); c, p, q = C[:, i, j].ravel(), b[:, i].ravel(), b[:, j].ravel()
    for u in range(5):
        for v in range(u, 5):
            m = ((p == u) & (q == v)) | ((p == v) & (q == u)); cnt[u, v] = cnt[v, u] = m.sum()
            if m.sum() > 200: lo[u, v] = lo[v, u] = np.quantile(c[m], .1); hi[u, v] = hi[v, u] = np.quantile(c[m], .9)
    for u in range(5):                                                      # no pairs with both views in this bin: best neighbour
        if cnt[u, u] <= 200: lo[u, u], hi[u, u] = lo[u].max(), hi[u].max()
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(dict(lo=lo.tolist(), hi=hi.tolist(), n=cnt.tolist()), open(path, 'w'), indent=1)
    return torch.tensor(lo, device=dev), torch.tensor(hi, device=dev)


class C2Terms:
    def __init__(self, dev, attr_path, band_path, bank=1024, rep_m=0.3):
        from disco_finetune import iresnet
        self.R = iresnet('iresnet50', dev); self.A = attr_net.load(attr_path, dev); self.dev, self.rep_m = dev, rep_m
        self.lo, self.hi = (t.float() for t in band_table(self.R, dev, band_path)); self.bank = torch.zeros(0, 512, device=dev); self.n_bank = bank; self.run = 0.1

    def band(self, y1, a1, y2, a2):
        i, j = [(y.abs() / YB).long().clamp(0, 4) for y in (y1, y2)]; t = ((a1 - a2).abs() / 40).clamp(0, 1)
        near = ((y1 - y2).abs() < YB) & (t < .25)                            # nearly the same request: identical faces are fine
        return self.lo[i, j] * (1 - .45 * t), torch.where(near, torch.ones_like(t), self.hi[i, j] * (1 - .15 * t))

    def __call__(self, img, yaw, age, K):
        '''img (B*K,3,256,256) in [-1,1], rows grouped by z -> dict of losses, dict of diagnostics'''
        x = Crop_and_resize((img.float().clamp(-1, 1) + 1) / 2); f = np.random.rand() < .5
        xa = attr_net.jitter(x.flip(3) if f else x)
        with torch.autocast('cuda', dtype=torch.bfloat16): py, pa = self.A(xa)
        py, pa = py.float() * (-1 if f else 1), pa.float()
        L = dict(yaw=F.smooth_l1_loss(py / 10, yaw / 10), age=F.smooth_l1_loss(pa / 10, age / 10))
        e = embed(self.R, x); B = len(e) // K; g = torch.arange(B, device=e.device).repeat_interleave(K)
        C = e @ e.T; i, j = torch.triu_indices(len(e), len(e), 1, device=e.device); s = g[i] == g[j]
        lo, hi = self.band(yaw[i[s]], age[i[s]], yaw[j[s]], age[j[s]]); c = C[i[s], j[s]]
        L['band'] = (F.relu(lo - c) + F.relu(c - hi)).mean()
        neg = [C.masked_fill(g[:, None] == g[None], -1.)] + ([e @ self.bank.T] if len(self.bank) else [])
        L['rep'] = F.relu(torch.cat(neg, 1).max(1).values - self.rep_m).mean()
        mc = C[i[~s], j[~s]].mean(); self.run = .98 * self.run + .02 * mc.item(); L['mean'] = mc * float(self.run > 0.02)
        self.bank = torch.cat([e.detach()[::K], self.bank])[:self.n_bank]
        return L, dict(yaw_mae=(py - yaw).abs().mean(), age_mae=(pa - age).abs().mean(), cos_same=c.mean(), in_band=((c >= lo) & (c <= hi)).float().mean(),
                       cos_diff=C[i[~s], j[~s]].mean())
