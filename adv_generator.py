'''
Adversarial latent generator for SynthDistill (opt-in category 'adv' in train_adaptive.py).

Idea: instead of hand-chosen edit axes (yaw, age), a conditional mapper on the frozen StyleGAN2-FFHQ learns, online
and against the current student, where the student disagrees with the frozen teacher, and the student is then
trained on those faces (still per-image MSE to the teacher embedding). As the student improves, the adversary has
to move on: an automatic curriculum. No real images; only the pretrained generator / discriminator and the frozen
teacher are used.

  w'_l = w + MLP((w - mu) / sd, z) for layers l < --adv_layers (one shared W edit) (z ~ N(0, I_32): several hard versions per source; layer
                                        groups as in age_mapper.py; zero-initialised last layers -> starts at w)

Adversary loss (minimised; the student / teacher are frozen during the adversary step):
  hard  : semi-hard target, not maximal difficulty (CemiFace / VariFace: maximal difficulty collapses training):
          relu(min(k * d0, d_max) - d), d = 1 - cos(student(x'), teacher(x')), d0 = the same for the source x
  real  : frozen StyleGAN2 discriminator floor relu(tau - D(x')), tau = --adv_real_q quantile on ordinary faces
  wprior: per-layer whitened Mahalanobis distance of w' above the 99% quantile of real w (balanced_mapper.WPrior)
  tq    : teacher-quality floor: |teacher(x')| >= 10% quantile of |teacher(x)| over the batch of sources (feature
          norm ~ face quality, MagFace); stops the adversary from winning with faces the teacher cannot read either
  id    : identity floor relu(m - cos(teacher(x'), teacher(x))): the hard face stays the same person in harder
          conditions; without it the adversary can make the face disappear (occluders / textures over the face)
  uni   : relu(U(x') - U(x)) on teacher embeddings: the hard faces must not collapse onto one prototype
  ms    : mode seeking: each source is edited with two codes z_a, z_b, and their teacher embeddings must differ
          (relu(m - (1 - cos(t_a, t_b)))), otherwise the mapper ignores z and gives one hard version per face
  color : colour-statistics match to the source (balanced_mapper.col_stats); without it the first thing the
          adversary finds is global darkening / backlight (a photometric shortcut that augmentation covers)
  reg   : |residual|^2
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import age_mapper as AM
from age_mapper import L, GROUPS
import balanced_mapper as BM

ZDIM = 32


class AdvMapper(nn.Module):
    '''one W-space edit r(w, z), applied to layers 0..n_layers-1; the fine layers (8-13: colour, lighting,
    micro-texture) stay at w. A single shared r keeps the edited part a proper W code (style mixing at layer
    n_layers, which StyleGAN was trained with); separate per-group edits gave incoherent W+ codes and broken faces,
    and editing the fine layers let the adversary win with lighting / texture artifacts'''
    def __init__(self, w_mean, w_std, hidden=512, n_layers=8):
        super().__init__()
        self.n_layers = n_layers
        self.register_buffer('mu', torch.as_tensor(w_mean)); self.register_buffer('sd', torch.as_tensor(w_std))
        self.net = nn.Sequential(nn.Linear(512 + ZDIM, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 512))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, w, z):
        r = self.net(torch.cat([(w - self.mu) / self.sd, z], 1))
        res = torch.zeros(len(w), L, w.shape[1], device=w.device)
        res[:, :self.n_layers] = r[:, None]
        return w[:, None].repeat(1, L, 1) + res, res


class Adversary:
    def __init__(self, dev, G, teacher, a):
        self.dev, self.G, self.T, self.a = dev, G, teacher, a
        W = np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[:50000]
        self.A = AdvMapper(W.mean(0).astype(np.float32), W.std(0).astype(np.float32) + 1e-3, n_layers=a.adv_layers).to(dev)
        self.opt = torch.optim.Adam(self.A.parameters(), lr=a.adv_lr, betas=(0.9, 0.99))
        self.D = AM.load_D(dev)
        self.wp = BM.WPrior().to(dev)
        with torch.no_grad():                                       # realism floor on ordinary faces
            sc = [self.D(AM.render(G, self.fresh(16)[:, None].repeat(1, L, 1), full=True)[1]) for _ in range(32)]
            self.tau = torch.quantile(torch.cat(sc), a.adv_real_q).item()
        self.log = {}

    @torch.no_grad()
    def fresh(self, n):
        return self.G.mapping(torch.randn(n, self.G.z_dim, device=self.dev), None, truncation_psi=1.0)[:, 0]

    @torch.no_grad()
    def sample(self, w):
        '''ws (n, L, 512) for StyleGAN rows of category adv'''
        return self.A(w, torch.randn(len(w), ZDIM, device=self.dev))[0]

    def temb(self, x01):
        with torch.autocast('cuda', dtype=torch.float16):
            return self.T.transform(x01 * 255.).float()

    def step(self, student):
        a = self.a; n = a.adv_bs
        w = self.fresh(n // 2).repeat(2, 1)                         # rows i and i + n/2: same source, different z
        was_training = student.training; student.eval()           # no BN statistics updates from the adversary
        with torch.no_grad():
            x0 = AM.render(self.G, w[:, None].repeat(1, L, 1)); t0 = self.temb(x0)
            d0 = 1 - F.cosine_similarity(student.fc(student.cnn((x0 - 0.5) / 0.5)), t0)
        ws, res = self.A(w, torch.randn(n, ZDIM, device=self.dev))
        x, full = AM.render(self.G, ws, full=True)
        t = self.temb(x); s = student.fc(student.cnn((x - 0.5) / 0.5))
        d = 1 - F.cosine_similarity(s, t)
        tgt = (a.adv_k * d0).clamp(max=a.adv_dmax)
        l = {'hard': F.relu(tgt - d).mean() * 10,
             'real': F.relu(self.tau - self.D(full)).mean(),
             'wprior': F.relu(self.wp.dist(ws) - self.wp.thr).mean(),
             'tq': F.relu(torch.quantile(t0.norm(dim=1), 0.1) - t.norm(dim=1)).mean() / t0.norm(dim=1).mean(),
             'uni': F.relu(BM.uniformity(F.normalize(t[:n // 2], dim=1)) - BM.uniformity(F.normalize(t0[:n // 2], dim=1))),
             'reg': res.pow(2).sum(-1).mean()}
        l['id'] = F.relu(a.adv_id_m - F.cosine_similarity(t, t0)).mean()
        ta, tb = t[:n // 2], t[n // 2:]
        l['ms'] = F.relu(a.adv_ms_m - (1 - F.cosine_similarity(ta, tb))).mean()
        wts = {'hard': 1., 'real': a.adv_l_real, 'wprior': a.adv_l_wprior, 'tq': a.adv_l_tq, 'uni': a.adv_l_uni, 'reg': a.adv_l_reg,
               'ms': a.adv_l_ms, 'id': a.adv_l_id}
        if a.adv_l_color > 0:
            l['color'] = (BM.col_stats(x) - BM.col_stats(x0)).abs().mean() * 10; wts['color'] = a.adv_l_color
        loss = sum(wts[k] * v for k, v in l.items())
        self.opt.zero_grad(set_to_none=True)
        loss.backward(inputs=list(self.A.parameters()))            # no gradients into the student / teacher
        self.opt.step()
        if was_training: student.train()
        with torch.no_grad():
            diag = dict(d=d.mean(), d0=d0.mean(), cos_src_T=F.cosine_similarity(t, t0).mean(), **l)
            for k, v in diag.items():
                self.log[k] = self.log.get(k, 0.) + float(v); self.log['_n'] = self.log.get('_n', 0) + (k == 'd')

    def pop_log(self):
        n = max(self.log.pop('_n', 1), 1); out = {k: round(v / n, 4) for k, v in self.log.items()}; self.log = {}
        return out

    @torch.no_grad()
    def grid(self, path, n_src=8, n_z=4, seed=7):
        from PIL import Image
        g = torch.Generator(device=self.dev).manual_seed(seed)
        w = self.G.mapping(torch.randn(n_src, self.G.z_dim, device=self.dev, generator=g), None, truncation_psi=1.0)[:, 0]
        rows = []
        for i in range(n_src):
            wi = w[i:i + 1].repeat(n_z, 1)
            x = AM.render(self.G, self.A(wi, torch.randn(n_z, ZDIM, device=self.dev, generator=g))[0])
            x0 = AM.render(self.G, w[i:i + 1, None].repeat(1, L, 1))
            rows.append(torch.cat([x0, x], 0).permute(2, 0, 3, 1).reshape(112, (1 + n_z) * 112, 3))
        Image.fromarray((torch.cat(rows, 0) * 255).round().byte().cpu().numpy()).save(path)

    def state(self):
        return {'A': self.A.state_dict(), 'opt': self.opt.state_dict(), 'tau': self.tau}

    def load(self, st):
        self.A.load_state_dict(st['A']); self.opt.load_state_dict(st['opt'])
