'''C2 networks: yaw/age-conditional StyleGAN2, warm-started so that step 0 is exactly the unconditional checkpoint.

G : stock Generator with c_dim = C_DIM. The first mapping layer grows from 512 to 1024 inputs; the new columns are zero
    and the old ones are multiplied by sqrt(2), because FullyConnectedLayer divides by sqrt(in_features) at run time.
D : stock discriminator + projection term, logit = out(h) + <proj(h), embed(c)> / sqrt(512), with proj zero-initialised
    (Miyato & Koyama 2018). The stock conditional head replaces `out`, so it cannot be warm-started exactly.
c : Fourier features of (yaw, age). Raw 2-D labels do not work: the mapping network normalises embed(c) to unit norm, so
    a small and a large yaw with the same yaw/age ratio would look the same. sin/cos pairs have constant norm.
    The embedding itself is a FROZEN orthogonal projection (G and D). When it was trained, it became nearly rank 1 within
    60 kimg, and normalise(u * s(c)) = u * sign(s(c)): the generator only heard "left / right" and "young / old".
'''
import os, sys, copy, pickle, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for q in (ROOT, os.path.join(ROOT, 'stylegan3')):
    if q not in sys.path: sys.path.append(q)
import numpy as np, torch, torch.nn as nn

SRC_PKL = os.path.join(ROOT, 'stylegan2-ffhq-256x256.pkl')
FREQS = (.5, 1.)          # low enough that sin(yaw) and cos(age) do not fold back inside the used range
C_DIM = 4 * len(FREQS)


def encode_c(yaw, age):
    '''yaw (deg), age (years), both (B,) -> (B, C_DIM)'''
    f = torch.tensor(FREQS, device=yaw.device)
    ty, ta = (yaw / 180 * math.pi)[:, None] * f, (age / 100 * math.pi)[:, None] * f
    return torch.cat([ty.sin(), ty.cos(), ta.sin(), ta.cos()], 1).float()


def fix_embed(fc, seed=0):
    '''orthonormal columns, zero bias: |embed(c)| = |c| = const, so the normalised embedding is linear in the features'''
    q, _ = torch.linalg.qr(torch.randn(fc.weight.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))
    with torch.no_grad(): fc.weight.copy_(q / fc.weight_gain); fc.bias.zero_()


def train_on(m):
    '''requires_grad for everything except the frozen label embedding'''
    m.requires_grad_(True); (m.mapping if hasattr(m, 'mapping') else m).embed.requires_grad_(False)


def load_src(path=SRC_PKL):
    import torch_utils  # noqa: F401
    with open(path, 'rb') as f: return pickle.load(f)


def warm_G(src, **extra):
    '''conditional copy of an unconditional generator; G(z, c) == src(z) for every c'''
    from training.networks_stylegan2 import Generator
    kw = copy.deepcopy(dict(src.init_kwargs)); kw.update(extra); kw['c_dim'] = C_DIM
    G = Generator(**kw); s, d = src.state_dict(), G.state_dict()
    for k in d:
        if k == 'mapping.fc0.weight':
            n = s[k].shape[1]; d[k].zero_(); d[k][:, :n] = s[k] * math.sqrt(d[k].shape[1] / n)
        elif not k.startswith('mapping.embed.'):
            d[k].copy_(s[k])
    G.load_state_dict(d); fix_embed(G.mapping.embed); return G


class CondD(nn.Module):
    def __init__(self, src, freeze_layers=10, cmap=512):
        super().__init__()
        from training.networks_stylegan2 import Discriminator, FullyConnectedLayer
        kw = copy.deepcopy(dict(src.init_kwargs)); kw['block_kwargs']['freeze_layers'] = freeze_layers
        self.base = Discriminator(**kw); self.base.load_state_dict(src.state_dict())
        self.embed = FullyConnectedLayer(C_DIM, cmap); self.proj = FullyConnectedLayer(self.base.b4.in_channels, cmap)
        fix_embed(self.embed); nn.init.zeros_(self.proj.weight); self.cmap = cmap

    def forward(self, img, c):
        x = None
        for r in self.base.block_resolutions: x, img = getattr(self.base, f'b{r}')(x, img)
        b = self.base.b4
        h = b.fc(b.conv(b.mbstd(x.float())).flatten(1))
        e = self.embed(c); e = e * (e.square().mean(1, keepdim=True) + 1e-8).rsqrt()
        return b.out(h) + (self.proj(h) * e).sum(1, keepdim=True) / math.sqrt(self.cmap)


def load_c2(path, dev):
    '''G_ema of a train_c2.py snapshot, ready for sampling: ws = G.mapping(z, encode_c(yaw, age))'''
    return load_src(path)['G_ema'].eval().requires_grad_(False).to(dev)
