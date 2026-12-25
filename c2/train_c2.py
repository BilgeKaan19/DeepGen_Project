'''C2: fine-tune StyleGAN2-FFHQ-256 into a yaw / age-conditional generator that keeps the person (single GPU).

Follows stylegan3/training/training_loop.py + loss.py (cfg stylegan2: non-saturating loss, lazy R1 and path length,
style mixing 0.9, ADA, EMA, resume settings). Added:
  - conditioning with an exact warm start (cond.py), rebalanced sampler and yaw-aware x-flip (data.py)
  - vicinal labels (CcGAN idea): N(0, sig) noise on the labels of real images and on the generator's requests
  - every --aux_every iterations: groups of K faces from the same z with different requests -> attr / band / rep / mean (losses.py)
  - for the first --map_kimg only the mapping network trains, then everything
ADA's x-flip is off, because D would see a flipped head with an unflipped yaw label.

    python c2/train_c2.py --name c2a --data data/ffhq256 --kimg 2000 [--resume]
Writes results/c2/<name>/: args.json, log.jsonl, grid_*.png, snap_*.pkl (G_ema, stock format), state.pt (resume).
'''
import os, sys, json, time, copy, pickle, argparse, threading, queue
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE):
    if q not in sys.path: sys.path.insert(0, q)
import numpy as np, torch, torch.nn.functional as F
from cond import SRC_PKL, encode_c, load_src, warm_G, CondD, train_on
from data import FaceData
from losses import C2Terms

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--name', required=True); p.add_argument('--data', default=os.path.join(ROOT, 'data', 'ffhq256'))
p.add_argument('--out', default=os.path.join(ROOT, 'results', 'c2')); p.add_argument('--src', default=SRC_PKL, help='unconditional start pkl (ours or a C1 snapshot)')
p.add_argument('--attr', default=os.path.join(ROOT, 'results', 'c2', 'attr_net.pt')); p.add_argument('--resume', action='store_true')
p.add_argument('--kimg', type=float, default=2000); p.add_argument('--batch', type=int, default=16); p.add_argument('--batch_gpu', type=int, default=8)
p.add_argument('--lr', type=float, default=0.002); p.add_argument('--c_boost', type=float, default=30., help='step multiplier of the new label inputs of the mapping network (which otherwise learns at lr / 100)'); p.add_argument('--gamma', type=float, default=0.82); p.add_argument('--freezed', type=int, default=10)
p.add_argument('--pl', type=float, default=2.0); p.add_argument('--mix', type=float, default=0.9); p.add_argument('--ada_target', type=float, default=0.6)
p.add_argument('--ada_kimg', type=float, default=100); p.add_argument('--ema_kimg', type=float, default=5)
p.add_argument('--beta', type=float, default=1.0); p.add_argument('--cap', type=float, default=6.0)
p.add_argument('--sig_yaw', type=float, default=5.0); p.add_argument('--sig_age', type=float, default=4.0)
p.add_argument('--map_kimg', type=float, default=15); p.add_argument('--aux_every', type=int, default=2); p.add_argument('--aux_ramp', type=float, default=20, help='kimg')
p.add_argument('--aux_z', type=int, default=4); p.add_argument('--aux_k', type=int, default=2); p.add_argument('--aux_dage', type=float, default=35.)
p.add_argument('--l_yaw', type=float, default=1.0); p.add_argument('--l_age', type=float, default=1.0); p.add_argument('--l_band', type=float, default=2.0); p.add_argument('--l_rep', type=float, default=1.0); p.add_argument('--l_mean', type=float, default=2.0)
p.add_argument('--log_kimg', type=float, default=4); p.add_argument('--snap_kimg', type=float, default=100); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); assert a.batch % a.batch_gpu == 0
dev = torch.device('cuda'); OUT = os.path.join(a.out, a.name); os.makedirs(OUT, exist_ok=True); ST = os.path.join(OUT, 'state.pt')
np.random.seed(a.seed); torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True

src = load_src(a.src)
from torch_utils.ops import conv2d_gradfix, grid_sample_gradfix
from training.augment import AugmentPipe
conv2d_gradfix.enabled = True; grid_sample_gradfix.enabled = True
G = warm_G(src['G'], fused_modconv_default='inference_only').to(dev).train().requires_grad_(False)
E = warm_G(src['G_ema']).to(dev).eval().requires_grad_(False)
D = CondD(src['D'], a.freezed).to(dev).train().requires_grad_(False); del src
aug = AugmentPipe(rotate90=1, xint=1, scale=1, rotate=1, aniso=1, xfrac=1, brightness=1, contrast=1, lumaflip=1, hue=1, saturation=1).to(dev).train().requires_grad_(False)
aug.p.copy_(torch.as_tensor(0.))
terms = C2Terms(dev, a.attr, os.path.join(a.out, 'band_table.json'))
IG, ID = 4, 16
adam = lambda m, r: torch.optim.Adam(m.parameters(), lr=a.lr * r / (r + 1), betas=(0., 0.99 ** (r / (r + 1))), eps=1e-8)
oG, oD = adam(G, IG), adam(D, ID); pl_mean = torch.zeros([], device=dev)
nimg = it = 0
if a.resume and os.path.exists(ST):
    s = torch.load(ST, map_location='cpu'); G.load_state_dict(s['G']); E.load_state_dict(s['E']); D.load_state_dict(s['D']); oG.load_state_dict(s['oG']); oD.load_state_dict(s['oD'])
    aug.p.copy_(s['p']); pl_mean.copy_(s['pl']); nimg, it = s['nimg'], s['it']; terms.bank = s['bank'].to(dev); terms.run = s['run']; torch.manual_seed(a.seed + nimg); np.random.seed((a.seed + nimg) % 2 ** 32); del s
    print(f'resumed at {nimg / 1e3:.1f} kimg', flush=True)
else: json.dump(vars(a), open(os.path.join(OUT, 'args.json'), 'w'), indent=1); open(os.path.join(OUT, 'log.jsonl'), 'w').close()

data = FaceData(a.data, a.beta, a.cap, seed=a.seed + nimg); lab = FaceData(a.data, a.beta, a.cap, seed=a.seed + nimg + 7)
Q = queue.Queue(8)
def loader():
    while True: x, y, g = data.batch(a.batch); Q.put((x.pin_memory(), y, g))
threading.Thread(target=loader, daemon=True).start()

vic = lambda y, g: (y + a.sig_yaw * torch.randn_like(y), (g + a.sig_age * torch.randn_like(g)).clamp(0, 95))
def ask(n):
    y, g = lab.labels(n); return vic(y.to(dev), g.to(dev))

def run_G(z, c):
    ws = G.mapping(z, c, update_emas=False)
    if a.mix > 0 and np.random.rand() < a.mix:
        k = np.random.randint(1, ws.shape[1]); ws = torch.cat([ws[:, :k], G.mapping(torch.randn_like(z), c)[:, k:]], 1)
    return G.synthesis(ws), ws

gz = torch.randn(5, 512, generator=torch.Generator().manual_seed(1)).to(dev); GY, GA = (-50., -25., 0., 25., 50.), (8., 25., 45., 70.)
@torch.no_grad()
def grid(path):
    '''left block: yaw sweep at age 35; right block: age sweep at yaw 0; one z per row, then the source image last'''
    from torchvision.utils import save_image
    c = [(y, 35.) for y in GY] + [(0., g) for g in GA]; cy, cg = (torch.tensor(v, device=dev) for v in zip(*c)); im = []
    for z in gz: im.append(E(z[None].repeat(len(c), 1), encode_c(cy, cg), noise_mode='const').float().cpu())
    save_image((torch.cat(im).clamp(-1, 1) + 1) / 2, path, nrow=len(c))

S = {}
def step(o, m):
    for q in m.parameters():
        if q.grad is not None: torch.nan_to_num(q.grad, nan=0, posinf=1e5, neginf=-1e5, out=q.grad)
    w = G.mapping.fc0.weight if m is G else None; old = w[:, G.z_dim:].detach().clone() if m is G else None
    o.step()
    if m is G: w.data[:, G.z_dim:] = old + a.c_boost * (w.data[:, G.z_dim:] - old)
def rec(**kw):
    for k, v in kw.items(): S.setdefault(k, []).append(v.detach().float().mean())
sp = F.softplus; sgn = []; t0 = time.time(); n0 = nimg; nlog = nsnap = nimg
if it == 0: grid(os.path.join(OUT, 'grid_0000.png'))
n_aug = a.batch // a.batch_gpu
while nimg < a.kimg * 1000:
    # ---- G
    warm = nimg < a.map_kimg * 1000; train = G.mapping if warm else G
    oG.zero_grad(set_to_none=True); train_on(train)
    for _ in range(n_aug):
        c = encode_c(*ask(a.batch_gpu)); img, _w = run_G(torch.randn(a.batch_gpu, 512, device=dev), c)
        l = sp(-D(aug(img), c)).mean(); (l / n_aug).backward(); rec(G=l)
    if it % a.aux_every == 0:
        y1, g1 = ask(a.aux_z); y, g = [y1], [g1]
        for _ in range(a.aux_k - 1):
            y.append(ask(a.aux_z)[0]); g.append((g1 + a.aux_dage * (2 * torch.rand_like(g1) - 1)).clamp(4, 85))
        y, g = torch.stack(y, 1).flatten(), torch.stack(g, 1).flatten(); z = torch.randn(a.aux_z, 512, device=dev).repeat_interleave(a.aux_k, 0)
        L, dg = terms(G.synthesis(G.mapping(z, encode_c(y, g))), y, g, a.aux_k); r = min(1., nimg / (a.aux_ramp * 1000 + 1e-9))
        (r * a.aux_every * (a.l_yaw * L['yaw'] + a.l_age * L['age'] + a.l_band * L['band'] + a.l_rep * L['rep'] + a.l_mean * L['mean'])).backward()
        rec(**{'l_' + k: v for k, v in L.items()}, **dg)
    step(oG, G)
    if it % IG == 0 and a.pl > 0 and not warm:
        oG.zero_grad(set_to_none=True); n = max(a.batch_gpu // 2, 1)
        for _ in range(n_aug):
            img, ws = run_G(torch.randn(n, 512, device=dev), encode_c(*ask(n))); noise = torch.randn_like(img) / 256.
            with conv2d_gradfix.no_weight_gradients(True): gr = torch.autograd.grad((img * noise).sum(), ws, create_graph=True)[0]
            ln = gr.square().sum(2).mean(1).sqrt(); m = pl_mean.lerp(ln.mean(), 0.01); pl_mean.copy_(m.detach()); pen = (ln - m).square().mean()
            (pen * a.pl * IG / n_aug).backward(); rec(pl=pen)
        step(oG, G)
    G.requires_grad_(False)

    # ---- D
    x, ry, rg = Q.get(); x = (x.to(dev, non_blocking=True).float() / 127.5 - 1).split(a.batch_gpu); rc = encode_c(*vic(ry.to(dev), rg.to(dev))).split(a.batch_gpu)
    oD.zero_grad(set_to_none=True); train_on(D)
    for xr, cr in zip(x, rc):
        c = encode_c(*ask(a.batch_gpu))
        with torch.no_grad(): img, ws = run_G(torch.randn(a.batch_gpu, 512, device=dev), c); G.mapping.w_avg.copy_(ws[:, 0].mean(0).lerp(G.mapping.w_avg, G.mapping.w_avg_beta))
        lf = sp(D(aug(img), c)).mean(); (lf / n_aug).backward()
        o = D(aug(xr), cr); lr_ = sp(-o).mean(); (lr_ / n_aug).backward(); sgn.append(o.detach().sign().mean()); rec(D=lf + lr_, real=o)
    step(oD, D)
    if it % ID == 0:
        oD.zero_grad(set_to_none=True)
        for xr, cr in zip(x, rc):
            xr = xr.detach().requires_grad_(True); o = D(aug(xr), cr)
            with conv2d_gradfix.no_weight_gradients(): gr = torch.autograd.grad(o.sum(), xr, create_graph=True)[0]
            r1 = gr.square().sum([1, 2, 3]).mean(); (r1 * a.gamma / 2 * ID / n_aug + 0 * o.mean()).backward(); rec(r1=r1)
        step(oD, D)
    D.requires_grad_(False)

    # ---- EMA, ADA, logs
    with torch.no_grad():
        b = 0.5 ** (a.batch / (a.ema_kimg * 1000))
        for pe, q in zip(E.parameters(), G.parameters()): pe.copy_(q.lerp(pe, b))
        for be, q in zip(E.buffers(), G.buffers()): be.copy_(q)
    nimg += a.batch; it += 1
    if it % 4 == 0 and a.ada_target > 0:
        aug.p.copy_((aug.p + torch.sign(torch.stack(sgn).mean() - a.ada_target) * a.batch * 4 / (a.ada_kimg * 1000)).clamp(0, 0.8)); sgn = []
    done = nimg >= a.kimg * 1000
    if done or nimg - nlog >= a.log_kimg * 1000:
        r = dict(kimg=round(nimg / 1e3, 1), sec_per_kimg=round((time.time() - t0) / (nimg - n0) * 1e3, 1), p=round(float(aug.p), 3), gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                 warm=warm, **{k: round(float(torch.stack(v).mean()), 4) for k, v in S.items()})
        print(json.dumps(r), flush=True); open(os.path.join(OUT, 'log.jsonl'), 'a').write(json.dumps(r) + '\n'); S = {}; nlog = nimg
        assert np.isfinite(r['G']) and np.isfinite(r['D']), 'diverged'
    if done or nimg - nsnap >= a.snap_kimg * 1000:
        k = f'{nimg // 1000:04d}'; grid(os.path.join(OUT, f'grid_{k}.png')); nsnap = nimg
        pickle.dump(dict(G_ema=copy.deepcopy(E).cpu(), args=vars(a), nimg=nimg), open(os.path.join(OUT, f'snap_{k}.pkl'), 'wb'))
        torch.save(dict(G=G.state_dict(), E=E.state_dict(), D=D.state_dict(), oG=oG.state_dict(), oD=oD.state_dict(), p=aug.p.cpu(), pl=pl_mean.cpu(), nimg=nimg, it=it, bank=terms.bank.cpu(), run=terms.run), ST + '.tmp')
        os.replace(ST + '.tmp', ST)
print('done', flush=True)
