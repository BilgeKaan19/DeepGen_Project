'''
Identity-preserving age mapper for the frozen StyleGAN2 (FFHQ-256) used by SynthDistill. Synthetic data only.

Generator change: a small conditional network M(w, dAge) adds an age edit to w in W+, on top of the best
linear edit (InterFaceGAN age direction with glasses / gender / beard / bald / smile / yaw projected out,
results/age_diag): w'_l = w + mask_l * k(dAge) * d_orth + t * MLP_g(l)(w, t), t = dAge / 30, three layer
groups (coarse 0-3, middle 4-7, fine 8-13), last layers zero-initialised (start = the linear edit).
Losses (all from frozen networks, no real images):
  age   : CLIP ViT-B/32 zero-shot apparent age of G(w') should be age(G(w)) + dAge
  id    : 1 - cos IResNet-50(G(w'), G(w))           (the teacher IResNet-100 is kept for evaluation)
  attr  : CLIP glasses / male / beard / smile probabilities unchanged
  reg   : |MLP residual|^2 (stay near the W distribution)
CLIP input is randomly shifted/flipped during training so the mapper cannot game one fixed view.
am3 options (opt-in, all off by default -> am1 / am2 unchanged), against artefacts at extreme ages:
  real  : frozen StyleGAN2-FFHQ discriminator, hinge relu(D(G(w)) - D(G(w'))): the edit may not look less real than the original
  id    : --id_margin m -> hinge relu(m - cos) instead of 1 - cos, so real aging may change the face a little
  age2  : CLIP ViT-B/16 as a second, independent apparent-age estimator (average of both age losses)
  lpips : VGG-LPIPS outside the face/hair ellipse (background texture; hair may grey, so it is not masked in)

    .venv/bin/python age_mapper.py train --name am1 [--smoke]
    .venv/bin/python age_mapper.py train --name am3 --prompts v2 --age_hi 85 --dmax_up 55 --l_bg 5 --l_chroma 20 \
        --l_real 1 --id_margin 0.75 --age2 --l_lpips 1 --steps 8000
    .venv/bin/python age_mapper.py eval --name am1
    .venv/bin/python age_mapper.py generate --name am1 --out data/sgage_128k --n_id 32000      # 4 ages / identity
    .venv/bin/python age_mapper.py generate --linear --out data/sglin_128k --n_id 32000        # linear-edit control
'''
import os, sys, json, time, math, argparse
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR); sys.path.insert(0, os.path.join(SCRIPT_DIR, 'results', 'age_mapper'))
os.environ['PATH'] = os.path.join(SCRIPT_DIR, '.venv', 'bin') + os.pathsep + os.environ['PATH']   # ninja for StyleGAN ops
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

OUT = os.path.join(SCRIPT_DIR, 'results', 'age_mapper')
L = 14
GROUPS = [range(0, 4), range(4, 8), range(8, 14)]
BASE_LAYERS = range(4, 14)
BASE_W_PER_YEAR = 2.35 / 8.8          # layers 4-13 linear edit: 2.35 W units gave +8.8 CLIP years (results/age_diag)
ATTRS = ['glasses', 'male', 'beard', 'smile']
EVAL_D = [-15, 10, 20, 30]


# ---------------------------------------------------------------------------------------------- frozen nets
def load_G(dev):
    from src.stylegan_utils import load_stylegan
    try:
        G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), dev)
        G.synthesis(torch.zeros(1, L, 512, device=dev), noise_mode='const')
    except Exception as e:
        print('custom StyleGAN ops unavailable, using reference ops:', str(e)[:80])
        G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), dev, ref_ops=True)
    return G.requires_grad_(False)


def render(G, ws, full=False):
    from src.stylegan_utils import Crop_and_resize
    img = (G.synthesis(ws, noise_mode='const').clamp(-1, 1) + 1) / 2
    c = Crop_and_resize(img)                                       # (B,3,112,112) in [0,1]
    return (c, img) if full else c


_BG = {}
def bg_mask(dev, res=64):
    '''1 outside an enlarged ellipse around face + hair of the aligned FFHQ frame (background, clothes, hat brim)'''
    if res not in _BG:
        y, x = torch.meshgrid(torch.linspace(0, 1, res), torch.linspace(0, 1, res), indexing='ij')
        _BG[res] = (((x - .5) / .36) ** 2 + ((y - .52) / .46) ** 2 > 1).float().to(dev)[None, None]
    return _BG[res]


def chroma(img, res=8):
    '''low-res Cb/Cr maps: colour (tint, hat / clothes / background colour) without luminance (wrinkles, grey hair)'''
    x = F.adaptive_avg_pool2d(img, res); r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([-.169 * r - .331 * g + .5 * b, .5 * r - .419 * g - .081 * b], 1)


def edit_drift(full, full0):
    '''background change (L1 at 64 px outside the face/hair ellipse) and colour change (Cb/Cr 8x8 L1)'''
    m = bg_mask(full.device)
    d = (F.adaptive_avg_pool2d(full, 64) - F.adaptive_avg_pool2d(full0, 64)).abs().mean(1, keepdim=True)
    return (d * m).sum((1, 2, 3)) / m.sum(), (chroma(full) - chroma(full0)).abs().mean((1, 2, 3))


def load_D(dev):
    '''frozen StyleGAN2-FFHQ-256 discriminator (same pickle as G), realism score of 256x256 images in [0, 1]'''
    import pickle
    with open(os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), 'rb') as f:
        D = pickle.load(f)['D']
    D = D.eval().requires_grad_(False).to(dev)
    def score(img01):                                               # minibatch-std layer needs groups of 4
        n = len(img01) // 4 * 4; assert n > 0, 'batch must hold >= 4 images'
        return D(img01[:n] * 2 - 1, None).flatten()
    return score


class ClipAge2:
    '''second apparent-age estimator: CLIP ViT-B/16 (OpenAI) on the v2 age prompts (results/age_mapper/clip_text_b16.py)'''
    def __init__(self, dev):
        from clipvit import load_clip_visual
        self.v = load_clip_visual(dev, '~/.cache/clip/ViT-B-16.pt', patch=16)
        d = np.load(os.path.join(OUT, 'clip_text_b16.npz'))
        self.age_txt = torch.tensor(d['age_txt'], device=dev); self.ages = torch.tensor(d['ages'], device=dev)

    def __call__(self, x01):
        return (100 * self.v(x01) @ self.age_txt.T).softmax(-1) @ self.ages


class Clip:
    def __init__(self, dev, prompts='v1'):
        from clipvit import load_clip_visual
        self.v = load_clip_visual(dev)
        d = np.load(os.path.join(OUT, 'clip_text.npz'))
        self.age_txt = torch.tensor(d['age_txt'], device=dev); self.ages = torch.tensor(d['ages'], device=dev)
        if prompts == 'v2':                                         # + 70 'seventies', 85 'eighties' (v1 tops out at 75)
            d2 = np.load(os.path.join(OUT, 'clip_text_v2.npz'))
            self.age_txt = torch.tensor(d2['age_txt'], device=dev); self.ages = torch.tensor(d2['ages'], device=dev)
        self.txt = {k: torch.tensor(d[f'txt_{k}'], device=dev) for k in ATTRS + ['bald']}

    def __call__(self, x01, aug=False):
        if aug:                                                     # random shift (+-6 px) and flip
            B = len(x01); pad = F.pad(x01, (6, 6, 6, 6), mode='replicate')
            i, j = np.random.randint(0, 13, 2); x01 = pad[:, :, i:i + 112, j:j + 112]
            if np.random.rand() < 0.5: x01 = x01.flip(3)
        f = self.v(x01)
        out = {'age': (100 * f @ self.age_txt.T).softmax(-1) @ self.ages}
        for k, t in self.txt.items():
            out[k] = (100 * f @ t.T).softmax(-1)[:, 0]
        return out


def orth_age_dir():
    '''best linear direction from results/age_diag: Cov(w, age) with Cov(w, attr) of yaw/glasses/male/beard/bald/smile projected out'''
    ad = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
    a = np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'attributes.npz'))
    x = np.load(os.path.join(SCRIPT_DIR, 'results', 'age_diag', 'attrs_extra.npz'))
    W = np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')
    idx = x['idx']; ok = dict(zip(a['idx'], a['ok'])); m = np.array([ok[i] for i in idx])
    Wc = np.asarray(W[idx[m]], np.float64); Wc -= Wc.mean(0)
    yd = dict(zip(a['idx'], a['yaw'])); aa = dict(zip(a['idx'], a['age']))
    T = {k: np.log(np.clip(x[k][m], .01, .99) / (1 - np.clip(x[k][m], .01, .99))) for k in ['glasses', 'male', 'beard', 'bald', 'smile']}
    T['yaw'] = np.array([yd[i] for i in idx[m]]); T['age'] = np.array([aa[i] for i in idx[m]])
    u = lambda v: v / np.linalg.norm(v)
    D = {k: u(Wc.T @ (y - y.mean())) for k, y in T.items()}
    N = np.stack([D[k] for k in ['yaw', 'glasses', 'male', 'beard', 'bald', 'smile']], 1)
    v = D['age'] - N @ np.linalg.lstsq(N, D['age'], rcond=None)[0]
    return u(v).astype(np.float32)


# ---------------------------------------------------------------------------------------------- mapper
class AgeMapper(nn.Module):
    def __init__(self, d_orth, w_mean, w_std, hidden=512, linear_only=False):
        super().__init__()
        self.register_buffer('d', torch.tensor(d_orth)); self.register_buffer('mu', torch.tensor(w_mean)); self.register_buffer('sd', torch.tensor(w_std))
        bm = torch.zeros(L, 1); bm[list(BASE_LAYERS)] = 1; self.register_buffer('bmask', bm)
        self.linear_only = linear_only
        self.nets = nn.ModuleList()
        for _ in GROUPS:
            n = nn.Sequential(nn.Linear(512 + 16, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                              nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 512))
            nn.init.zeros_(n[-1].weight); nn.init.zeros_(n[-1].bias)
            self.nets.append(n)
        self.register_buffer('freqs', torch.arange(1, 9).float() * math.pi / 2)

    def forward(self, w, dage):
        '''w (B,512), dage (B,) years -> ws (B,14,512), residual (B,14,512)'''
        t = (dage / 30.)[:, None]
        base = (dage * BASE_W_PER_YEAR)[:, None, None] * self.bmask * self.d
        ws = w[:, None].repeat(1, L, 1) + base
        res = torch.zeros_like(ws)
        if not self.linear_only:
            h = torch.cat([(w - self.mu) / self.sd, torch.sin(self.freqs * t), torch.cos(self.freqs * t) - 1], 1)
            for g, n in zip(GROUPS, self.nets):
                res[:, list(g)] = (t * n(h))[:, None]
        return ws + res, res


def build(dev, linear_only=False):
    W = np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[:50000]
    return AgeMapper(orth_age_dir(), W.mean(0).astype(np.float32), W.std(0).astype(np.float32) + 1e-3, linear_only=linear_only).to(dev)


# ---------------------------------------------------------------------------------------------- eval
class Evaluator:
    def __init__(self, dev, G, clip, n=400, D=None, age2=None, eval_d=EVAL_D):
        from eg3d_faces import teacher
        from disco_finetune import iresnet
        self.G, self.clip, self.dev, self.D, self.age2, self.eval_d = G, clip, dev, D, age2, eval_d
        self.T = teacher(dev); self.T50 = iresnet('iresnet50', dev)
        self.w = torch.from_numpy(np.load(os.path.join(SCRIPT_DIR, 'data', 'synth_256k', 'w.npy'), mmap_mode='r')[-n:].copy()).to(dev)

    def temb(self, x01):
        with torch.autocast('cuda', dtype=torch.float16):
            return F.normalize(self.T.transform((x01 * 255).round().float()).float(), dim=1)

    @torch.no_grad()
    def __call__(self, M, grid_path=None):
        out, grid = {}, []
        r0 = [render(self.G, self.w[s:s + 50, None].repeat(1, L, 1), full=True) for s in range(0, len(self.w), 50)]
        x0s = [r[0] for r in r0]; f0s = [r[1] for r in r0]
        c0 = [self.clip(x) for x in x0s]; e0 = [self.temb(x) for x in x0s]
        a0 = torch.cat([c['age'] for c in c0])
        if self.D: r0 = [self.D(f) for f in f0s]
        if self.age2: b0 = [self.age2(x) for x in x0s]
        for D in self.eval_d:
            ages, ids, att, flips, bgs, chs = [], [], {k: [] for k in ATTRS + ['bald']}, [], [], []
            reals, ages2 = [], []
            for k, s in enumerate(range(0, len(self.w), 50)):
                w = self.w[s:s + 50]
                ws, _ = M(w, torch.full((len(w),), float(D), device=self.dev))
                x, full = render(self.G, ws, full=True); c = self.clip(x)
                bg, ch = edit_drift(full, f0s[k]); bgs.append(bg); chs.append(ch)
                ages.append(c['age']); ids.append((self.temb(x) * e0[k]).sum(1))
                if self.D: reals.append(self.D(full) - r0[k])          # realism change (D logit, edited - original)
                if self.age2: ages2.append(self.age2(x) - b0[k])
                for a in att: att[a].append(((c[a] > .5).float() - (c0[k][a] > .5).float()))
                if k == 0: grid.append(x[:6])
            da = (torch.cat(ages) - a0); idv = torch.cat(ids)
            out[f'{D:+d}'] = {'dage': round(da.mean().item(), 1), 'id_T': round(idv.mean().item(), 3),
                              'bg': round(torch.cat(bgs).mean().item(), 4), 'chroma': round(torch.cat(chs).mean().item(), 4),
                              **{f'd_{a}': round(torch.cat(v).mean().item(), 3) for a, v in att.items()}}
            if self.D: out[f'{D:+d}']['d_real'] = round(torch.cat(reals).mean().item(), 3)
            if self.age2: out[f'{D:+d}']['dage_b16'] = round(torch.cat(ages2).mean().item(), 1)
        if grid_path:
            from PIL import Image
            g = torch.stack([x0s[0][:6]] + grid, 1)                 # (6, 1+len(D), 3, 112, 112)
            g = (g.permute(0, 3, 1, 4, 2).reshape(6 * 112, g.shape[1] * 112, 3) * 255).round().byte().cpu().numpy()
            Image.fromarray(g).save(grid_path)
        return out


# ---------------------------------------------------------------------------------------------- commands
def cmd_train(a):
    dev = torch.device(a.device); torch.manual_seed(a.seed); np.random.seed(a.seed)
    d = os.path.join(OUT, a.name); os.makedirs(d, exist_ok=True)
    G = load_G(dev); clip = Clip(dev, a.prompts)
    Dsc = load_D(dev) if a.l_real > 0 else None
    age2 = ClipAge2(dev) if a.age2 else None
    if a.l_lpips > 0:
        import lpips
        LP = lpips.LPIPS(net='vgg', spatial=True, verbose=False).to(dev).eval().requires_grad_(False)
    from disco_finetune import iresnet, embed
    R50 = iresnet('iresnet50', dev)
    M = build(dev); opt = torch.optim.Adam(M.parameters(), lr=a.lr, betas=(0.9, 0.99))
    ev = Evaluator(dev, G, clip, n=a.n_eval, D=Dsc, age2=age2)
    log = open(os.path.join(d, 'log.txt'), 'a')
    def say(s):
        print(s, flush=True); log.write(s + '\n'); log.flush()
    say(f'[eval linear start] {json.dumps(ev(M, os.path.join(d, "grid_0.png")))}')
    t0 = time.time(); acc = {}
    for step in range(1, a.steps + 1):
        with torch.no_grad():
            w = G.mapping(torch.randn(a.bs, 512, device=dev), None, truncation_psi=1.0)[:, 0]
            x0, f0 = render(G, w[:, None].repeat(1, L, 1), full=True); c0 = clip(x0); e0 = embed(R50, x0 * 255)
            if Dsc: r0 = Dsc(f0)
            if age2: b0 = age2(x0)
            target = torch.empty(a.bs, device=dev).uniform_(a.age_lo, a.age_hi)
            dage = (target - c0['age']).clamp(-a.dmax_down, a.dmax_up)
        ws, res = M(w, dage)
        x, full = render(G, ws, full=True); c = clip(x, aug=True)
        l_bg, l_ch = (v.mean() for v in edit_drift(full, f0))
        l_age = F.smooth_l1_loss((c['age'] - c0['age'] - dage) / 10, torch.zeros_like(dage))
        cos = (embed(R50, x * 255) * e0).sum(1)
        l_id = F.relu(a.id_margin - cos).mean() if a.id_margin > 0 else (1 - cos).mean()
        extra = {}
        if age2:
            extra['age2'] = F.smooth_l1_loss((age2(x) - b0 - dage) / 10, torch.zeros_like(dage))
            l_age = 0.5 * (l_age + extra['age2'])
        if Dsc: extra['real'] = F.relu(r0 - Dsc(full)).mean()
        if a.l_lpips > 0:
            m = bg_mask(dev, full.shape[-1])
            extra['lpips'] = ((LP(full * 2 - 1, f0 * 2 - 1) * m).sum((1, 2, 3)) / m.sum()).mean()
        l_attr = sum((c[k] - c0[k]).abs().mean() for k in ATTRS) / len(ATTRS)
        l_reg = res.pow(2).sum(-1).mean()
        loss = l_age + a.l_id * l_id + a.l_attr * l_attr + a.l_reg * l_reg + a.l_bg * l_bg + a.l_chroma * l_ch
        loss = loss + a.l_real * extra.get('real', 0.) + a.l_lpips * extra.get('lpips', 0.)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        for k, v in dict(age=l_age, id=l_id, attr=l_attr, reg=l_reg, bg=l_bg, chroma=l_ch, err=(c['age'] - c0['age'] - dage).abs().mean(), cos=cos.mean(), **extra).items():
            acc[k] = acc.get(k, 0) + v.item()
        if step % a.log_every == 0:
            say(f'step {step}  ' + '  '.join(f'{k} {v / a.log_every:.4f}' for k, v in acc.items()) + f'  {(time.time() - t0) / step:.2f}s/step')
            acc = {}
        if step % a.eval_every == 0 or step == a.steps:
            torch.save({'M': M.state_dict(), 'step': step, 'args': vars(a)}, os.path.join(d, 'ckpt.pt'))
            say(f'[eval {step}] {json.dumps(ev(M, os.path.join(d, f"grid_{step}.png")))}')
    open(os.path.join(d, 'done'), 'w').close()


def mapper_prompts(name):
    if not name: return 'v1'
    return torch.load(os.path.join(OUT, name, 'ckpt.pt'), map_location='cpu')['args'].get('prompts', 'v1')


def load_mapper(dev, name):
    M = build(dev); M.load_state_dict(torch.load(os.path.join(OUT, name, 'ckpt.pt'), map_location='cpu')['M']); return M.eval()


def cmd_eval(a):
    dev = torch.device('cuda'); G = load_G(dev); clip = Clip(dev, mapper_prompts(a.name))
    ev = Evaluator(dev, G, clip, n=a.n_eval, D=load_D(dev) if a.realism else None, age2=ClipAge2(dev) if a.realism else None,
                   eval_d=a.eval_d)
    sfx = '' if a.eval_d == EVAL_D else '_' + '_'.join(f'{x:+d}' for x in a.eval_d)
    res = {} if a.no_linear else {'linear (layers 4-13)': ev(build(dev, linear_only=True), os.path.join(OUT, f'grid_linear{sfx}.png'))}
    if a.name:
        res[a.name] = ev(load_mapper(dev, a.name), os.path.join(OUT, a.name, f'grid_eval{sfx}.png'))
    for k, v in res.items():
        print(k); [print(f'   dAge target {D}: {r}') for D, r in v.items()]
    json.dump(res, open(os.path.join(OUT, f'eval_{a.name or "linear"}{sfx}.json'), 'w'), indent=1)


@torch.no_grad()
def cmd_generate(a):
    '''n_id identities x (original + 3 target ages: young / middle / old) -> cached dataset (generate_dataset.py format)'''
    from eg3d_faces import teacher
    dev = torch.device('cuda'); G = load_G(dev); clip = Clip(dev, 'v1' if a.linear else mapper_prompts(a.name)); T = teacher(dev)
    M = build(dev, linear_only=True) if a.linear else load_mapper(dev, a.name)
    os.makedirs(a.out, exist_ok=True); K = 1 if a.single else 4; n = a.n_id * K
    om = np.lib.format.open_memmap
    IMG = om(os.path.join(a.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(n, 3, 112, 112))
    EMB = om(os.path.join(a.out, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
    WW = om(os.path.join(a.out, 'w.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
    meta_age = np.zeros((n, 3), np.float32)                         # target dAge, CLIP age before, CLIP age after
    g = torch.Generator(device=dev).manual_seed(a.seed); t0 = time.time()
    bins = [(10, 25), (32, 50), tuple(a.old_bin)]
    for s in range(0, a.n_id, a.bs):
        b = min(a.bs, a.n_id - s)
        w = G.mapping(torch.randn(b, 512, device=dev, generator=g), None, truncation_psi=1.0)[:, 0]
        x0 = render(G, w[:, None].repeat(1, L, 1)); age0 = clip(x0)['age']
        if a.single:                    # one image per identity: original or one of the 3 age bins (1/4 each)
            v = torch.randint(0, 4, (b,), device=dev, generator=g)
            lo_hi = torch.tensor([(0., 0.)] + bins, device=dev)[v]
            tgt = lo_hi[:, 0] + (lo_hi[:, 1] - lo_hi[:, 0]) * torch.rand(b, device=dev, generator=g)
            dage = torch.where(v > 0, (tgt - age0).clamp(-a.dmax_down, a.dmax_up), torch.zeros_like(tgt))
            x1 = render(G, M(w, dage)[0]); x1 = torch.where((v > 0)[:, None, None, None], x1, x0)
            xs, ds = [x1], [dage]
        else:
            xs, ds = [x0], [torch.zeros(b, device=dev)]
        for lo, hi in ([] if a.single else bins):
            tgt = lo + (hi - lo) * torch.rand(b, device=dev, generator=g)
            dage = (tgt - age0).clamp(-a.dmax_down, a.dmax_up)
            xs.append(render(G, M(w, dage)[0])); ds.append(dage)
        for v, (x, dd) in enumerate(zip(xs, ds)):
            u8 = (x * 255).round().clamp(0, 255)
            with torch.autocast('cuda', dtype=torch.float16):
                e = T.transform(u8).float()
            i = np.arange(s, s + b) * K + v                          # identity-major order: 4 consecutive rows
            IMG[i] = u8.byte().cpu().numpy(); EMB[i] = e.cpu().numpy(); WW[i] = w.cpu().numpy()
            meta_age[i, 0] = dd.cpu().numpy(); meta_age[i, 1] = age0.cpu().numpy(); meta_age[i, 2] = clip(x)['age'].cpu().numpy()
        if (s // a.bs) % 200 == 0:
            r = (s + b) / (time.time() - t0); print(f'{s + b}/{a.n_id} identities, {r:.1f} id/s', flush=True)
    for X in (IMG, EMB, WW): X.flush()
    np.save(os.path.join(a.out, 'age_meta.npy'), meta_age)
    json.dump({'format_version': 1, 'n': n, 'done': n, 'complete': True, 'source': 'age_mapper',
               'mapper': 'linear (layers 4-13, attrs projected out)' if a.linear else a.name, 'n_id': a.n_id,
               'versions': ('one per identity: ' if a.single else '') + f'original + targets U[10,25], U[32,50], U{list(a.old_bin)} (CLIP years)', 'single': a.single, 'seed': a.seed,
               'image_size': 112, 'w_dim': 512, 'teacher_fp16': True,
               'created': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'{n} faces ({a.n_id} identities x {K} ages) -> {a.out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('train')
    s.add_argument('--name', required=True); s.add_argument('--steps', type=int, default=4000); s.add_argument('--bs', type=int, default=8)
    s.add_argument('--lr', type=float, default=1e-4); s.add_argument('--l_id', type=float, default=1.0)
    s.add_argument('--l_attr', type=float, default=1.0); s.add_argument('--l_reg', type=float, default=0.01)
    s.add_argument('--age_lo', type=float, default=10); s.add_argument('--age_hi', type=float, default=72)
    s.add_argument('--dmax_up', type=float, default=45); s.add_argument('--dmax_down', type=float, default=35)
    s.add_argument('--n_eval', type=int, default=400); s.add_argument('--seed', type=int, default=0)
    s.add_argument('--log_every', type=int, default=50); s.add_argument('--eval_every', type=int, default=500)
    s.add_argument('--smoke', action='store_true')
    s.add_argument('--l_bg', type=float, default=0., help='v2: keep the background (L1 outside the face/hair ellipse)')
    s.add_argument('--l_chroma', type=float, default=0., help='v2: keep colours (low-res Cb/Cr) -> no sepia tint / hat recolouring')
    s.add_argument('--prompts', choices=['v1', 'v2'], default='v1', help='v2: CLIP age prompts up to 85')
    s.add_argument('--l_real', type=float, default=0., help='am3: frozen-discriminator realism hinge')
    s.add_argument('--id_margin', type=float, default=0., help='am3: identity hinge relu(m - cos) instead of 1 - cos (0 = off)')
    s.add_argument('--age2', action='store_true', help='am3: CLIP ViT-B/16 as a second age estimator')
    s.add_argument('--l_lpips', type=float, default=0., help='am3: VGG-LPIPS on the background')
    s.add_argument('--device', default='cuda')
    s = sp.add_parser('eval'); s.add_argument('--name', default=None); s.add_argument('--n_eval', type=int, default=400)
    s.add_argument('--realism', action='store_true', help='also report discriminator realism change and ViT-B/16 age')
    s.add_argument('--eval_d', type=int, nargs='+', default=EVAL_D); s.add_argument('--no_linear', action='store_true')
    s = sp.add_parser('generate')
    s.add_argument('--name', default=None); s.add_argument('--linear', action='store_true'); s.add_argument('--out', required=True)
    s.add_argument('--n_id', type=int, default=32000); s.add_argument('--bs', type=int, default=32); s.add_argument('--seed', type=int, default=7)
    s.add_argument('--dmax_up', type=float, default=45); s.add_argument('--dmax_down', type=float, default=35)
    s.add_argument('--single', action='store_true', help='one image per identity (random version) instead of 4')
    s.add_argument('--old_bin', type=float, nargs=2, default=[58, 75], help='target CLIP-age range of the old version')
    a = p.parse_args()
    if a.cmd == 'train' and a.smoke:
        a.steps, a.n_eval, a.log_every, a.eval_every, a.name = 20, 50, 5, 20, a.name + '_smoke'
    {'train': cmd_train, 'eval': cmd_eval, 'generate': cmd_generate}[a.cmd](a)
