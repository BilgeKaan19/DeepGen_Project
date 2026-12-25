'''
Balanced mapping network for the frozen StyleGAN2 (FFHQ-256): data-free rebalancing of the generator's pose / age
distribution. No real images; only the pretrained generator and frozen networks are used.

Problem: StyleGAN2-FFHQ can render older faces and strong yaw, but its mapping network rarely lands there
(0.5% strong profiles, few faces over 65). The synthesis network stays frozen; a new conditional mapping
B(w, yaw*, age*) moves a sampled w to a W+ code whose face has the requested yaw (deg) and apparent age (years):
  w'_l = w + yaw step (all layers) + age step (layers 4-13, attributes projected out)       linear start
         + s * MLP_g(l)(w, yaw*, age*, d_yaw, d_age),   s = |(d_yaw/45, d_age/30)|              learned correction
(three layer groups as in age_mapper.py, zero-initialised last layers, so training starts at the linear edit).
Targets are drawn from a balanced (uniform) yaw x age grid -> the output distribution is balanced by construction,
and the student pipeline can ask for any bin directly.

Losses (frozen networks only):
  yaw   : small CNN trained on synthetic labels only (EG3D camera yaw, calibrated MediaPipe yaw of StyleGAN faces;
          results/balanced_mapper/yaw_net.py). Independent check: MediaPipe on the outputs (eval, .venv-label)
  age   : CLIP ViT-B/32 zero-shot apparent age (v2 prompts, = am2 / am3); ViT-B/16 age is the independent check
  est2  : optional: also train against ViT-B/16 age (then it is no longer independent)
  real  : frozen StyleGAN2-FFHQ discriminator, hinge relu(tau - D(x')); tau = --real_q quantile of D on ordinary
          samples, i.e. "at least as real as the least-real 10% of normal faces" (an absolute floor, because D
          itself scores rare poses lower)
  div   : diversity, so many sources do not collapse onto one elderly-profile prototype:
          weak identity anchor relu(m - cos IResNet-50(x', x)), m = --id_margin (each output stays tied to its source)
          + uniformity relu(U(x') - U(x)), U = log mean exp(-2 |e_i - e_j|^2) over the batch (IResNet-50 embeddings)
  attr  : CLIP glasses / male / beard / smile kept (otherwise age brings glasses, yaw changes gender, ...)
  reg   : |MLP residual|^2
The teacher IResNet-100 is never used in training (evaluation only).

bm2 options (all opt-in; defaults reproduce bm1). bm1's grids showed: faces break when a young face is pushed
+60 years, ageing opens the mouth, and the MLP games CLIP age with an orange skin / saturated-background cast.
  --rel_age R    targets: age ~ U(age0 - R, age0 + R) clipped to [age_lo, age_hi] (age0 = linear W predictor), so no
                 child -> elderly jumps; old targets still come from older sources. Also used for eval targets / grid
  --l_color      colour statistics (per-channel mean / std of the full image, outer border = background, centre =
                 skin) kept equal to the source image: blocks the colour-cast shortcut; pose-insensitive
  --l_wprior     stay inside the region of W the synthesis net was trained on: per-layer whitened (PCA) Mahalanobis
                 distance of w'_l above the --wprior_q quantile of real w is penalised
  --l_lpips_bg   perceptual (LPIPS-VGG, spatial) distance to the source on the outer border only (background texture)
  --attr_extra   also keep CLIP mouth_open / teeth (results/balanced_mapper/clip_text_bm2.npz)
bm3 options (opt-in). bm2's grids: colour fixed, but ageing still opens the mouth (CLIP mouth / teeth scores are
too weak a signal).
  --l_mouth      MouthNet (results/balanced_mapper/mouth/mouth_net.py: small CNN on MediaPipe lip-gap labels of
                 ordinary and edited synthetic faces, yaw-insensitive) output kept equal to the source
  --orth_mouth   project the W-space mouth-opening direction (Cov(w, lip gap), 40k labelled faces) out of the age
                 step of the linear start (renormalised), so the MLP does not have to undo it
Eval adds d_p10 (10% quantile of D, the tail that the mean hid), col_shift (colour-stat change vs source, x100),
mouth_open / teeth change, and w_maha_p90.

    .venv/bin/python results/balanced_mapper/yaw_net.py                     # once: yaw estimator (CPU ok)
    .venv/bin/python balanced_mapper.py train --name bm1 [--smoke] [--device cpu]
    .venv/bin/python balanced_mapper.py eval --name bm1                     # also --linear for the linear start
'''
import os, sys, json, time, math, argparse
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import age_mapper as AM
from age_mapper import L, GROUPS, BASE_LAYERS, BASE_W_PER_YEAR, ATTRS, render

OUT = os.path.join(SCRIPT_DIR, 'results', 'balanced_mapper')
CAL = json.load(open(os.path.join(SCRIPT_DIR, 'results', 'verify_dirs', 'report.json')))['calib_deg_per_ratio']
EVAL_YAW = [-45, -25, 0, 25, 45]
EVAL_AGE = [15, 35, 55, 75]
EVAL_DAGE = [-20, 0, 20, 35]                    # grid rows relative to the source age when --rel_age is set
EXTRA_ATTRS = ['mouth_open', 'teeth']


# ---------------------------------------------------------------------------------------------- estimators
class Est:
    '''yaw (deg) from the synthetic-label yaw CNN (results/balanced_mapper/yaw_net.py); apparent age and attribute
    probabilities from CLIP ViT-B/32 (b16: ViT-B/16 age only, as the second estimator); random shift / flip when aug'''
    def __init__(self, dev, b16=False, extra=False):
        sys.path.insert(0, OUT); from yaw_net import load as load_yaw
        self.c = AM.ClipAge2(dev) if b16 else AM.Clip(dev, 'v2')
        self.v, self.attr = self.c.v, (None if b16 else dict(self.c.txt))
        self.keys = list(ATTRS)
        if extra and not b16:
            d = np.load(os.path.join(OUT, 'clip_text_bm2.npz'))
            for k in EXTRA_ATTRS: self.attr[k] = torch.tensor(d[f'txt_{k}'], device=dev)
            self.keys += EXTRA_ATTRS
        self.age_txt, self.ages = self.c.age_txt, self.c.ages
        self.yaw = None if b16 else load_yaw(dev)
        self.mouth = None
        if extra and not b16 and os.path.exists(os.path.join(MOUTH, 'mouth_net.pt')):
            sys.path.insert(0, MOUTH); from mouth_net import load as load_mouth; self.mouth = load_mouth(dev)

    def __call__(self, x01, aug=False):
        flip = False
        if aug:
            pad = F.pad(x01, (6, 6, 6, 6), mode='replicate'); i, j = np.random.randint(0, 13, 2)
            x01 = pad[:, :, i:i + 112, j:j + 112]; flip = np.random.rand() < 0.5
            if flip: x01 = x01.flip(3)
        f = self.v(x01)
        out = {'age': (100 * f @ self.age_txt.T).softmax(-1) @ self.ages}
        if self.yaw is not None: out['yaw'] = self.yaw(x01) * (-1 if flip else 1)
        if self.mouth is not None: out['mouth'] = self.mouth(x01)
        if self.attr is not None:
            for k in self.keys: out[k] = (100 * f @ self.attr[k].T).softmax(-1)[:, 0]
        return out


# ---------------------------------------------------------------------------------------------- bm2 terms
def col_stats(x01, b=14, c=28):
    '''per-channel mean / std over the full image, the outer border (background) and the centre (skin): (B, 18)'''
    m = torch.ones_like(x01[:1, :1]); m[..., b:-b, b:-b] = 0
    s = x01.shape[-1]; ctr = x01[..., s // 2 - c:s // 2 + c, s // 2 - c:s // 2 + c]
    def ms(v, w=None):
        if w is None: return torch.cat([v.mean((2, 3)), v.std((2, 3))], 1)
        mu = (v * w).sum((2, 3)) / w.sum(); var = ((v - mu[..., None, None]) ** 2 * w).sum((2, 3)) / w.sum()
        return torch.cat([mu, (var + 1e-8).sqrt()], 1)
    return torch.cat([ms(x01), ms(x01, m), ms(ctr)], 1)


class WPrior(nn.Module):
    '''whitened (PCA) Mahalanobis distance per W layer, normalised by 512; thr = q quantile on real w'''
    def __init__(self, q=0.99, n=50000):
        super().__init__()
        # torch.linalg, not np.linalg: numpy 1.23's bundled OpenBLAS picks a broken kernel on this Xeon (Sapphire Rapids)
        # unless OPENBLAS_CORETYPE is set (np.linalg.eigh / solve return wrong results)
        W = torch.tensor(np.asarray(np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[:n]), dtype=torch.float64)
        mu = W.mean(0); X = W - mu; lam, U = torch.linalg.eigh(X.T @ X / (len(X) - 1)); lam = lam.clamp_min(lam.max() * 1e-6)
        self.register_buffer('mu', mu.float()); self.register_buffer('P', (U / lam.sqrt()).float())
        self.thr = float(torch.quantile(self.dist(W[:10000].float()), q))

    def dist(self, v):
        return (((v - self.mu) @ self.P) ** 2).mean(-1)


# ---------------------------------------------------------------------------------------------- mapper
def fourier(t, freqs):
    return torch.cat([torch.sin(freqs * t), torch.cos(freqs * t) - 1], 1)


class BalancedMapper(nn.Module):
    def __init__(self, d_age, ad, w_mean, w_std, hidden=512, linear_only=False):
        super().__init__()
        t = lambda k: torch.tensor(np.asarray(ad[k], np.float32))
        self.register_buffer('d_age', torch.tensor(d_age)); self.register_buffer('d_yaw', t('yaw_dir'))
        self.register_buffer('yaw_beta', t('yaw_beta')); self.register_buffer('age_beta', t('age_beta'))
        self.yaw_b, self.age_b = float(ad['yaw_b']), float(ad['age_b'])
        self.deg_per_w = float(ad['yaw_gain']) * CAL                  # yaw degrees per W unit along yaw_dir
        self.register_buffer('mu', torch.tensor(w_mean)); self.register_buffer('sd', torch.tensor(w_std))
        bm = torch.zeros(L, 1); bm[list(BASE_LAYERS)] = 1; self.register_buffer('bmask', bm)
        self.register_buffer('freqs', torch.arange(1, 5).float() * math.pi / 2)
        self.linear_only = linear_only
        self.nets = nn.ModuleList()
        for _ in GROUPS:
            n = nn.Sequential(nn.Linear(512 + 32, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                              nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 512))
            nn.init.zeros_(n[-1].weight); nn.init.zeros_(n[-1].bias)
            self.nets.append(n)

    def predict(self, w):
        '''linear W-space predictors (results/attr_dirs.npz): yaw (deg, MediaPipe-calibrated), age (CLIP years)'''
        return (w @ self.yaw_beta + self.yaw_b) * CAL, w @ self.age_beta + self.age_b

    def forward(self, w, yaw_t, age_t):
        '''w (B,512), targets yaw (deg), age (years) -> ws (B,14,512), residual'''
        yaw0, age0 = self.predict(w)
        dy, da = yaw_t - yaw0, age_t - age0
        ws = w[:, None].repeat(1, L, 1) + (dy / self.deg_per_w)[:, None, None] * self.d_yaw \
            + (da * BASE_W_PER_YEAR)[:, None, None] * self.bmask * self.d_age
        res = torch.zeros_like(ws)
        if not self.linear_only:
            ty, ta = (dy / 45.)[:, None], (da / 30.)[:, None]
            s = torch.sqrt(ty ** 2 + ta ** 2 + 1e-6)
            h = torch.cat([(w - self.mu) / self.sd, fourier(yaw_t[:, None] / 60., self.freqs), fourier(age_t[:, None] / 60., self.freqs),
                           fourier(ty, self.freqs), fourier(ta, self.freqs)], 1)
            for g, n in zip(GROUPS, self.nets):
                res[:, list(g)] = (s * n(h))[:, None]
        return ws + res, res


MOUTH = os.path.join(OUT, 'mouth')


def mouth_dir():
    '''unit W direction of mouth opening: Cov(w, MediaPipe lip-gap label) over the labelled synth_256k faces'''
    y = np.load(os.path.join(MOUTH, 'synth40k.npy')).astype(np.float64); ok = np.isfinite(y)
    W = np.asarray(np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[:len(y)], np.float64)[ok]
    v = (W - W.mean(0)).T @ (y[ok] - y[ok].mean()); return v / np.linalg.norm(v)


def build(dev, linear_only=False, orth_mouth=False):
    W = np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[:50000]
    ad = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
    d_age = AM.orth_age_dir().astype(np.float64)
    if orth_mouth:
        m = mouth_dir(); d_age = d_age - (d_age @ m) * m; d_age /= np.linalg.norm(d_age)
    return BalancedMapper(d_age.astype(np.float32), ad, W.mean(0).astype(np.float32), W.std(0).astype(np.float32) + 1e-3,
                          linear_only=linear_only).to(dev)


def load_mapper(dev, name):
    ck = torch.load(os.path.join(OUT, name, 'ckpt.pt'), map_location='cpu')
    M = build(dev, orth_mouth=ck['args'].get('orth_mouth', False)); M.load_state_dict(ck['M']); return M.eval()


def uniformity(e):
    d = torch.cdist(e, e).pow(2); n = len(e)
    off = d[~torch.eye(n, dtype=torch.bool, device=e.device)]
    return torch.log(torch.exp(-2 * off).mean())


def sample_targets(n, a, dev, gen=None, age0=None):
    '''uniform yaw; age uniform on [age_lo, age_hi], or (--rel_age R) uniform on [age0 - R, age0 + R] within it'''
    yaw = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * a.yaw_max
    u = torch.rand(n, device=dev, generator=gen)
    if getattr(a, 'rel_age', 0) > 0 and age0 is not None:
        lo = (age0 - a.rel_age).clamp(a.age_lo, a.age_hi); hi = (age0 + a.rel_age).clamp(a.age_lo, a.age_hi)
        return yaw, lo + (hi - lo) * u
    return yaw, a.age_lo + (a.age_hi - a.age_lo) * u


# ---------------------------------------------------------------------------------------------- eval
class Evaluator:
    '''fixed 400 faces (last rows of synth_256k w) with fixed uniform targets; training estimators + independent ones'''
    def __init__(self, dev, G, est, a, n=400):
        from eg3d_faces import teacher
        self.G, self.est, self.dev, self.a = G, est, dev, a
        self.T = teacher(dev)
        self.D = AM.load_D(dev)
        self.est2 = Est(dev, b16=True)               # independent age estimator (ViT-B/16), unless trained with --est2
        self.w = torch.from_numpy(np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[-n:].copy()).to(dev)
        ad = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
        self.age0 = self.w @ torch.tensor(np.asarray(ad['age_beta'], np.float32), device=dev) + float(ad['age_b'])
        g = torch.Generator(device=dev).manual_seed(123)
        self.yt, self.at = sample_targets(n, a, dev, g, age0=self.age0)
        self.wp = WPrior().to(dev)

    def temb(self, x01):
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.dev.type == 'cuda'):
            return F.normalize(self.T.transform((x01 * 255).round().float()).float(), dim=1)

    @torch.no_grad()
    def stats(self, ws_fn, bs=50):
        r = {k: [] for k in ['yaw', 'age', 'yaw2', 'age2', 'd', 'e', 'id', 'col', 'wm'] + EXTRA_ATTRS + ['mouth']}
        for s in range(0, len(self.w), bs):
            w = self.w[s:s + bs]
            x0 = render(self.G, w[:, None].repeat(1, L, 1)); e0 = self.temb(x0)
            ws = ws_fn(w, self.yt[s:s + bs], self.at[s:s + bs])
            x, full = render(self.G, ws, full=True)
            o = self.est(x); r['yaw'].append(o['yaw']); r['age'].append(o['age'])
            r['col'].append((col_stats(x) - col_stats(x0)).abs().mean(1) * 100); r['wm'].append(self.wp.dist(ws).max(1).values)
            o0 = self.est(x0)
            for k in EXTRA_ATTRS + ['mouth']:
                if k in o: r[k].append(o[k] - o0[k])
            if self.est2:
                r['age2'].append(self.est2(x)['age'])
            r['d'].append(self.D(full)); e = self.temb(x); r['e'].append(e); r['id'].append((e * e0).sum(1))
        return {k: torch.cat(v) for k, v in r.items() if v}

    @torch.no_grad()
    def __call__(self, M, grid_path=None, d_ref=None):
        orig = self.stats(lambda w, y, g: w[:, None].repeat(1, L, 1))
        new = self.stats(lambda w, y, g: M(w, y, g)[0])
        def summ(r, tgt):
            e = r['e']; c = e @ e.T; n = len(e)
            o = {'d_real': round(r['d'].mean().item(), 3), 'd_p10': round(torch.quantile(r['d'].float(), 0.1).item(), 3),
                 'pair_cos_T': round(c[~torch.eye(n, dtype=torch.bool, device=e.device)].mean().item(), 4),
                 'w_maha_p90': round(torch.quantile(r['wm'].float(), 0.9).item(), 2), 'w_maha_thr': round(self.wp.thr, 2)}
            if tgt:
                o['col_shift'] = round(r['col'].mean().item(), 2)
                for k in EXTRA_ATTRS + ['mouth']:
                    if k in r: o[f'{k}_delta'] = round(r[k].mean().item(), 3)
                if 'mouth' in r: o['mouth_open_frac'] = round((r['mouth'] > 0.1).float().mean().item(), 3)   # lip gap opened by >0.1
            for k in ['yaw', 'yaw2']:
                if k in r: o[f'abs{k}>30'] = round((r[k].abs() > 30).float().mean().item(), 3)
            for k in ['age', 'age2']:
                if k in r: o[f'{k}>60'] = round((r[k] > 60).float().mean().item(), 3); o[f'{k}<20'] = round((r[k] < 20).float().mean().item(), 3)
            if tgt:
                for k in ['yaw', 'yaw2']:
                    if k in r: o[f'{k}_mae'] = round((r[k] - self.yt).abs().mean().item(), 1)
                for k in ['age', 'age2']:
                    if k in r: o[f'{k}_mae'] = round((r[k] - self.at).abs().mean().item(), 1)
                o['id_T_src'] = round(r['id'].mean().item(), 3)
            return o
        out = {'original': summ(orig, False), 'balanced': summ(new, True)}
        if grid_path:
            from PIL import Image
            rows = []
            for i in range(4):                                       # 4 faces: yaw x age grid each
                w = self.w[i:i + 1].repeat(len(EVAL_YAW) * len(EVAL_AGE), 1)
                rows_age = EVAL_AGE
                if getattr(self.a, 'rel_age', 0) > 0:          # rows relative to this face's predicted age
                    rows_age = [min(max(self.age0[i].item() + d, self.a.age_lo), self.a.age_hi) for d in EVAL_DAGE]
                yy = torch.tensor([y for g in rows_age for y in EVAL_YAW], device=self.dev, dtype=torch.float32)
                gg = torch.tensor([g for g in rows_age for y in EVAL_YAW], device=self.dev, dtype=torch.float32)
                x = render(self.G, M(w, yy, gg)[0]).view(len(EVAL_AGE), len(EVAL_YAW), 3, 112, 112)
                x0 = render(self.G, self.w[i:i + 1, None].repeat(1, L, 1))
                x = torch.cat([x0[None].repeat(len(EVAL_AGE), 1, 1, 1, 1), x], 1)
                rows.append(x.permute(0, 3, 1, 4, 2).reshape(len(EVAL_AGE) * 112, (1 + len(EVAL_YAW)) * 112, 3))
            g = (torch.cat(rows, 0) * 255).round().byte().cpu().numpy()
            Image.fromarray(g).save(grid_path)
        return out


# ---------------------------------------------------------------------------------------------- commands
def cmd_train(a):
    dev = torch.device(a.device); torch.manual_seed(a.seed); np.random.seed(a.seed)
    d = os.path.join(OUT, a.name); os.makedirs(d, exist_ok=True)
    G = AM.load_G(dev); est = Est(dev, extra=True); est2 = Est(dev, b16=True) if a.est2 else None
    akeys = ATTRS + (EXTRA_ATTRS if a.attr_extra else [])
    wp = WPrior(a.wprior_q).to(dev) if a.l_wprior > 0 else None
    lp = None
    if a.l_lpips_bg > 0:
        import lpips
        lp = lpips.LPIPS(net='vgg', spatial=True, verbose=False).to(dev).eval().requires_grad_(False)
        bmask = torch.ones(1, 1, 112, 112, device=dev); bmask[..., 14:-14, 14:-14] = 0
    Dsc = AM.load_D(dev)
    from disco_finetune import iresnet
    R50 = iresnet('iresnet50', dev)
    def emb(x01):
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            return F.normalize(R50((x01 * 255 - 127.5) / 128).float(), dim=1)
    with torch.no_grad():                                           # realism floor: D quantile on ordinary samples
        sc = []
        for _ in range(a.tau_batches):
            w = G.mapping(torch.randn(16, 512, device=dev), None, truncation_psi=1.0)[:, 0]
            sc.append(Dsc(render(G, w[:, None].repeat(1, L, 1), full=True)[1]))
        tau = torch.quantile(torch.cat(sc), a.real_q).item()
    if a.l_mouth > 0: assert est.mouth is not None, 'train MouthNet first (results/balanced_mapper/mouth/mouth_net.py)'
    M = build(dev, orth_mouth=a.orth_mouth); opt = torch.optim.Adam(M.parameters(), lr=a.lr, betas=(0.9, 0.99))
    ev = Evaluator(dev, G, est, a, n=a.n_eval)
    log = open(os.path.join(d, 'log.txt'), 'a')
    def say(s):
        print(s, flush=True); log.write(s + '\n'); log.flush()
    say(f'args {json.dumps(vars(a))}\nrealism floor tau = D quantile {a.real_q} = {tau:.3f}')
    say(f'[eval linear start] {json.dumps(ev(M, os.path.join(d, "grid_0.png")))}')
    t0 = time.time(); acc = {}
    for step in range(1, a.steps + 1):
        with torch.no_grad():
            w = G.mapping(torch.randn(a.bs, 512, device=dev), None, truncation_psi=1.0)[:, 0]
            x0 = render(G, w[:, None].repeat(1, L, 1)); c0 = est(x0); e0 = emb(x0)
            yaw_t, age_t = sample_targets(a.bs, a, dev, age0=M.predict(w)[1])
        ws, res = M(w, yaw_t, age_t)
        x, full = render(G, ws, full=True); c = est(x, aug=True)
        l_yaw = F.smooth_l1_loss((c['yaw'] - yaw_t) / 10, torch.zeros_like(yaw_t))
        l_age = F.smooth_l1_loss((c['age'] - age_t) / 10, torch.zeros_like(age_t))
        extra = {}
        if est2:
            extra['age2'] = F.smooth_l1_loss((est2(x, aug=True)['age'] - age_t) / 10, torch.zeros_like(age_t))
            l_age = 0.5 * (l_age + extra['age2'])
        dsc = Dsc(full); l_real = F.relu(tau - dsc).mean()
        e = emb(x); cos = (e * e0).sum(1)
        l_id = F.relu(a.id_margin - cos).mean()
        l_uni = F.relu(uniformity(e) - uniformity(e0))
        l_attr = sum((c[k] - c0[k]).abs().mean() for k in akeys) / len(akeys)
        l_reg = res.pow(2).sum(-1).mean()
        loss = a.l_yaw * l_yaw + l_age + a.l_real * l_real + a.l_id * l_id + a.l_uni * l_uni + a.l_attr * l_attr + a.l_reg * l_reg
        if a.l_color > 0:
            extra['color'] = (col_stats(x) - col_stats(x0)).abs().mean() * 10; loss = loss + a.l_color * extra['color']
        if wp is not None:
            extra['wprior'] = F.relu(wp.dist(ws) - wp.thr).mean(); loss = loss + a.l_wprior * extra['wprior']
        if a.l_mouth > 0:
            extra['mouth'] = F.smooth_l1_loss(c['mouth'] * 10, c0['mouth'] * 10); loss = loss + a.l_mouth * extra['mouth']
        if lp is not None:
            extra['lpips_bg'] = (lp(x * 2 - 1, x0 * 2 - 1) * bmask).sum((1, 2, 3)).mean() / bmask.sum()
            loss = loss + a.l_lpips_bg * extra['lpips_bg']
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        for k, v in dict(yaw=l_yaw, age=l_age, real=l_real, id=l_id, uni=l_uni, attr=l_attr, reg=l_reg,
                         yaw_err=(c['yaw'] - yaw_t).abs().mean(), age_err=(c['age'] - age_t).abs().mean(),
                         cos=cos.mean(), D=dsc.mean(), **extra).items():
            acc[k] = acc.get(k, 0) + v.item()
        if step % a.log_every == 0:
            say(f'step {step}  ' + '  '.join(f'{k} {v / a.log_every:.4f}' for k, v in acc.items()) + f'  {(time.time() - t0) / step:.2f}s/step')
            acc = {}
        if step % a.eval_every == 0 or step == a.steps:
            torch.save({'M': M.state_dict(), 'step': step, 'args': vars(a), 'tau': tau}, os.path.join(d, 'ckpt.pt'))
            say(f'[eval {step}] {json.dumps(ev(M, os.path.join(d, f"grid_{step}.png")))}')
    open(os.path.join(d, 'done'), 'w').close()


def cmd_eval(a):
    dev = torch.device(a.device); G = AM.load_G(dev); est = Est(dev, extra=True)
    ev = Evaluator(dev, G, est, a, n=a.n_eval)
    M = build(dev, linear_only=True) if a.linear else load_mapper(dev, a.name)
    tag = ('linear' if a.linear else a.name) + (f'_rel{a.rel_age:g}' if a.rel_age > 0 else '')
    d = os.path.join(OUT, tag); os.makedirs(d, exist_ok=True)
    r = ev(M, os.path.join(d, 'grid_eval.png')); print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(d, 'eval.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    for name in ['train', 'eval']:
        s = sp.add_parser(name)
        s.add_argument('--name', default=None); s.add_argument('--device', default='cuda'); s.add_argument('--n_eval', type=int, default=400)
        s.add_argument('--yaw_max', type=float, default=50, help='targets: yaw ~ U(-yaw_max, yaw_max) deg')
        s.add_argument('--age_lo', type=float, default=12); s.add_argument('--age_hi', type=float, default=80)
        s.add_argument('--seed', type=int, default=0)
        s.add_argument('--rel_age', type=float, default=0, help='>0: age target within +-R years of the source age (bm2)')
        if name == 'eval': s.add_argument('--linear', action='store_true', help='evaluate the linear start (no MLP)')
    s = sp.choices['train']
    s.add_argument('--steps', type=int, default=8000); s.add_argument('--bs', type=int, default=8); s.add_argument('--lr', type=float, default=1e-4)
    s.add_argument('--l_yaw', type=float, default=1.0); s.add_argument('--l_real', type=float, default=1.0)
    s.add_argument('--real_q', type=float, default=0.1); s.add_argument('--tau_batches', type=int, default=64)
    s.add_argument('--l_id', type=float, default=1.0); s.add_argument('--id_margin', type=float, default=0.3)
    s.add_argument('--l_uni', type=float, default=1.0); s.add_argument('--l_attr', type=float, default=1.0)
    s.add_argument('--l_reg', type=float, default=0.01); s.add_argument('--est2', action='store_true')
    s.add_argument('--log_every', type=int, default=50); s.add_argument('--eval_every', type=int, default=1000)
    s.add_argument('--l_color', type=float, default=0); s.add_argument('--l_wprior', type=float, default=0)
    s.add_argument('--wprior_q', type=float, default=0.99); s.add_argument('--l_lpips_bg', type=float, default=0)
    s.add_argument('--attr_extra', action='store_true')
    s.add_argument('--l_mouth', type=float, default=0); s.add_argument('--orth_mouth', action='store_true')
    s.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.cmd == 'train':
        assert a.name, '--name required'
        if a.smoke: a.steps, a.n_eval, a.log_every, a.eval_every, a.tau_batches, a.name = 4, 8, 2, 4, 1, a.name + '_smoke'
    {'train': cmd_train, 'eval': cmd_eval}[a.cmd](a)
