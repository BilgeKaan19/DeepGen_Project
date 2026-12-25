'''
Pose-contrastive fine-tuning of DiscoFaceGAN (generator-side method; no real images anywhere).

Each step samples B identities (z_id with expression / lighting / pitch / roll / noise) and renders each one
twice with the generator being trained: x_f at near-frontal yaw (|yaw| <= yaw_f) and x_p at a large yaw
(yaw_p_lo <= |yaw| <= yaw_p_hi). Losses:

  L_con     InfoNCE over critic embeddings: x_p[i] must match x_f[i] (detached) against x_f[j != i] and a queue
            of frontal embeddings from the frozen original generator G0 (negatives prevent identity collapse).
  L_anchor  LPIPS(x_f, G0(same latent)) + (1 - cos) of critic embeddings: the frontal view stays the original
            identity, so profiles are pulled towards it rather than the reverse.
  L_adv     softplus(-D(x_p)) with DiscoFaceGAN's own discriminator, frozen (realism without real data).
  L_pose    squared error (in units of 10 deg) of a synthetic-only pose regressor on x_p's yaw / pitch, so the
            generator cannot raise identity agreement by turning profiles back towards frontal.

--objective hard (hard-sample generator; targets the distillation loss itself): B faces with yaw ~ U(+-max_yaw)
as in the dataset, and
  L_hard    cosine(student(x), teacher(x)) on the aligned crops, minimized (faces the student gets wrong);
            with --hard_delta > 0 only down to (cosine on G0's face - delta), i.e. bounded, relative hardness
  L_idfloor relu(id_floor - cosine(teacher(x), teacher(G0 x))): the teacher must still see the same person
            (v1 without delta / floor, synthesis layers trainable, painted an adversarial patch under the nose)
  L_trust   relu(LPIPS(x, G0(same latent)) - margin): only bounded changes from the original generator
  L_real    relu(D(G0 x) - D(x)): no face may look less real to the frozen discriminator than its original
  L_pose    as above, on every face
The student is the released SynthDistill TinyFaR-A checkpoint (the start of every 5-round run).

Critics are ArcFace IResNet-50 + IResNet-34 (with crop jitter / flips); the SynthDistill teacher (IResNet-100)
is held out and only used for evaluation, so "critic up, teacher flat" exposes critic hacking.

    python disco_finetune.py --name base                       # -> results/discoft/base/{log.jsonl, grid_*.png, G.pt}
    python disco_finetune.py --name base --eval_only           # baseline metrics of the original generator
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from disco_torch import load, N_LAT, N_NOISE, C_ID, C_EXP
from disco_pose import load_pose
from eg3d_faces import align, teacher

BOB = os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61')
LMK3D = os.path.join(SCRIPT_DIR, 'results', 'disco', 'lmk3d.npz')
EVAL_YAWS = [0, 15, 30, 45, 60, 75, 90]
STUDENT = os.path.join(SCRIPT_DIR, 'checkpoints', 'SynthDistill-TinyFaR-A.pt')


def load_student(dev, path=STUDENT):
    from src.Network import LightNetwork
    S = LightNetwork(model_name='tinynet_a')
    sd = torch.load(path, map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd and 'optimizer' in sd:
        sd = sd['model']
    S.load_state_dict(sd, strict=True)
    return S.to(dev).eval().requires_grad_(False)


def student_embed(S, crop255):
    return F.normalize(S((crop255 / 255 - 0.5) / 0.5).float(), dim=1)


# ---------------------------------------------------------------------------------------------- crops
class Cropper:
    '''3D landmarks projected with each image's rotation (as in disco_faces.py crop) -> ArcFace 112 crops'''
    def __init__(self, dev, path=LMK3D):
        f = np.load(path)
        self.X = torch.tensor(f['X'], dtype=torch.float32, device=dev)
        self.t = torch.tensor(f['t'], dtype=torch.float32, device=dev)
        self.order, self.signs = str(f['order']), torch.tensor(f['signs'], dtype=torch.float32, device=dev)

    def lmk512(self, rot):                                              # rot (B,3) [pitch, yaw, roll] rad
        p, y, r = (rot * self.signs).unbind(1)
        c, s, o, z = torch.cos, torch.sin, torch.ones_like(p), torch.zeros_like(p)
        M = {'x': torch.stack([o, z, z, z, c(p), -s(p), z, s(p), c(p)], 1),
             'y': torch.stack([c(y), z, s(y), z, o, z, -s(y), z, c(y)], 1),
             'z': torch.stack([c(r), -s(r), z, s(r), c(r), z, z, z, o], 1)}
        R = M[self.order[0]].view(-1, 3, 3) @ M[self.order[1]].view(-1, 3, 3) @ M[self.order[2]].view(-1, 3, 3)
        P = torch.einsum('nij,kj->nki', R, self.X)
        uv = torch.stack([P[..., 0] + self.t[0], -P[..., 1] + self.t[1]], -1)
        return uv * 2 + 0.5                                             # 256 px -> 512 px centres

    def __call__(self, img, rot, jitter=None):
        '''img: generator output in [-1, 1] (B,3,256,256) -> crops in [0, 255] (B,3,112,112), differentiable'''
        lmk = self.lmk512(rot.detach())
        if jitter is not None:                                          # random similarity: +-3% scale, +-3 deg, +-4 px
            B = len(lmk)
            sc = 1 + 0.06 * (torch.rand(B, 1, 1, device=lmk.device, generator=jitter) - 0.5)
            th = torch.deg2rad(6 * (torch.rand(B, device=lmk.device, generator=jitter) - 0.5))
            Rm = torch.stack([torch.cos(th), -torch.sin(th), torch.sin(th), torch.cos(th)], 1).view(B, 2, 2)
            ctr = lmk.mean(1, keepdim=True)
            sh = 8 * (torch.rand(B, 1, 2, device=lmk.device, generator=jitter) - 0.5)
            lmk = (lmk - ctr) @ Rm.transpose(1, 2) * sc + ctr + sh
        x = F.interpolate((img + 1) / 2, size=512, mode='bilinear', align_corners=False)
        crop = align(x, lmk).clamp(0, 1) * 255
        if jitter is not None:
            flip = torch.rand(len(crop), device=crop.device, generator=jitter) < 0.5
            crop = torch.where(flip[:, None, None, None], crop.flip(3), crop)
        return crop


def iresnet(name, dev):
    from src import iresnet as m
    ck = {'iresnet34': 'iresnet34-5b0d0e90.pth', 'iresnet50': 'iresnet50-7f187506.pth',
          'iresnet100': 'iresnet100-73e07ba7.pth'}[name]
    net = getattr(m, name)(os.path.join(BOB, ck))
    return net.to(dev).eval().requires_grad_(False)


def embed(net, crop255):
    with torch.autocast('cuda', dtype=torch.float16):
        return F.normalize(net((crop255 - 127.5) / 128).float(), dim=1)


# ---------------------------------------------------------------------------------------------- sampling
def sample(B, a, dev, gen):
    lat = torch.randn(B, N_LAT, device=dev, generator=gen)
    noise = torch.randn(B, N_NOISE, device=dev, generator=gen)
    u = lambda: torch.rand(B, device=dev, generator=gen)
    yaw_f = (2 * u() - 1) * a.yaw_f
    sign = torch.where(u() < 0.5, -1.0, 1.0)
    yaw_p = sign * (a.yaw_p_lo + (a.yaw_p_hi - a.yaw_p_lo) * u())
    rot = torch.zeros(2 * B, 3, device=dev)
    rot[:, 1] = torch.deg2rad(torch.cat([yaw_f, yaw_p]))
    return lat.repeat(2, 1), noise.repeat(2, 1), rot


def rot_of(coeff):
    return coeff[:, C_ID + C_EXP:C_ID + C_EXP + 3]


# ---------------------------------------------------------------------------------------------- evaluation
class Evaluator:
    '''fixed identities x yaws: held-out teacher cosine to the frontal view, critic cosine, cross-identity
    teacher cosine (diversity), pose error, crop sharpness, frontal drift from G0 (LPIPS)'''
    def __init__(self, a, dev, T, critic, P, cropper, lp, G0, S, D):
        self.dev, self.T, self.critic, self.P, self.crop, self.lp, self.S, self.D = dev, T, critic, P, cropper, lp, S, D
        g = torch.Generator(device=dev).manual_seed(12345)
        n = a.eval_ids
        self.lat = torch.randn(n, N_LAT, device=dev, generator=g)
        self.noise = torch.randn(n, N_NOISE, device=dev, generator=g)
        self.sign = torch.where(torch.arange(n, device=dev) % 2 == 0, 1.0, -1.0)
        self.ref0 = self.render(G0, 0)[0]
        self.ref = {}
        for yaw in EVAL_YAWS:                                           # original generator: teacher emb, D score
            img, coeff = self.render(G0, yaw)
            crop = self.crop(img, rot_of(coeff))
            self.ref[yaw] = (F.normalize(self.T.transform(crop).float(), dim=1), self.D(img).mean().item())

    @torch.no_grad()
    def render(self, G, yaw):
        rot = torch.zeros(len(self.lat), 3, device=self.dev)
        rot[:, 1] = torch.deg2rad(self.sign * yaw)
        out = []
        for s in range(0, len(self.lat), 16):
            img, coeff = G(self.lat[s:s + 16], self.noise[s:s + 16], rot[s:s + 16], (0., 1., 0.), psi=1.0)
            out.append((img, coeff))
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    @torch.no_grad()
    def __call__(self, G):
        res, crops = {}, {}
        for yaw in EVAL_YAWS:
            img, coeff = self.render(G, yaw)
            crop = self.crop(img, rot_of(coeff))
            crops[yaw] = (img, crop)
            e_t = F.normalize(self.T.transform(crop).float(), dim=1)
            e_c = embed(self.critic, crop)
            pred = torch.rad2deg(self.P(img))
            tgt = torch.rad2deg(rot_of(coeff))
            gray = crop.mean(1, keepdim=True) / 255
            lap = F.conv2d(gray, torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32,
                                              device=self.dev).view(1, 1, 3, 3))
            e_s = student_embed(self.S, crop)
            res[yaw] = {'e_t': e_t, 'e_c': e_c, 'st': (e_s * e_t).sum(1).mean().item(),
                        'src': (e_t * self.ref[yaw][0]).sum(1).mean().item(),
                        'dD': self.D(img).mean().item() - self.ref[yaw][1], 'yaw_err': (pred[:, 1] - tgt[:, 1]).abs().mean().item(),
                        'yaw_bias': ((pred[:, 1] - tgt[:, 1]) * self.sign).mean().item(),
                        'sharp': lap.var((1, 2, 3)).mean().item() * 1e3}
        m = {}
        for yaw in EVAL_YAWS:
            r = res[yaw]
            m[f'tcos{yaw}'] = (r['e_t'] * res[0]['e_t']).sum(1).mean().item() if yaw else None
            m[f'ccos{yaw}'] = (r['e_c'] * res[0]['e_c']).sum(1).mean().item() if yaw else None
            m[f'st{yaw}'] = r['st']; m[f'src{yaw}'] = r['src']; m[f'dD{yaw}'] = r['dD']
            m[f'yawerr{yaw}'] = r['yaw_err']; m[f'yawbias{yaw}'] = r['yaw_bias']; m[f'sharp{yaw}'] = r['sharp']
        m = {k: (round(v, 4) if v is not None else None) for k, v in m.items() if v is not None}
        e0 = res[0]['e_t']
        S = e0 @ e0.T
        n = len(S)
        m['tcos_diff_id'] = round(((S.sum() - S.diag().sum()) / (n * n - n)).item(), 4)
        m['tcos_prof'] = round(float(np.mean([m[f'tcos{y}'] for y in (45, 60, 75, 90)])), 4)
        img0 = crops[0][0]
        m['lpips_frontal_vs_G0'] = round(self.lp(F.avg_pool2d(img0, 2), F.avg_pool2d(self.ref0, 2)).mean().item(), 4)
        return m, crops

    def grid(self, crops, path, k=6):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(k, len(EVAL_YAWS), figsize=(1.4 * len(EVAL_YAWS), 1.45 * k))
        for i in range(k):
            for j, yaw in enumerate(EVAL_YAWS):
                ax[i, j].imshow(((crops[yaw][0][i] + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy())
                ax[i, j].axis('off')
                if i == 0:
                    ax[i, j].set_title(f'{yaw}°', fontsize=8)
        fig.tight_layout(pad=0.1)
        fig.savefig(path, dpi=90)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- main
def trainable(G, which):
    G.requires_grad_(False)
    G.mapping.requires_grad_(True)
    if which == 'coarse':
        for layer in G.synthesis.layers[:8]:                            # 4..32 px
            layer.requires_grad_(True)
            layer.noise_const.requires_grad_(False)
    elif which == 'all':
        G.synthesis.requires_grad_(True)
    G.vae.requires_grad_(False)                                         # frozen, as in the original training
    return [p for p in G.parameters() if p.requires_grad]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--steps', type=int, default=6000); p.add_argument('--bs', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--objective', choices=['con', 'hard'], default='con')
    p.add_argument('--max_yaw', type=float, default=70.0, help='hard: yaw ~ U(+-max_yaw) as in the dataset')
    p.add_argument('--l_trust', type=float, default=10.0); p.add_argument('--trust_margin', type=float, default=0.15)
    p.add_argument('--l_real', type=float, default=1.0)
    p.add_argument('--hard_delta', type=float, default=0.15, help='hard: max cosine drop per face vs G0; 0 = unbounded')
    p.add_argument('--id_floor', type=float, default=0.7); p.add_argument('--l_id', type=float, default=10.0)
    p.add_argument('--student', default=STUDENT)
    p.add_argument('--train', choices=['mapping', 'coarse', 'all'], default='coarse')
    p.add_argument('--critic', choices=['ens', 'teacher'], default='ens',
                   help='ens = IResNet-50 + IResNet-34 (teacher held out); teacher = ablation')
    p.add_argument('--tau', type=float, default=0.1); p.add_argument('--queue', type=int, default=4096)
    p.add_argument('--no_neg', action='store_true', help='ablation: positive cosine only, no negatives')
    p.add_argument('--l_anchor', type=float, default=1.0); p.add_argument('--l_adv', type=float, default=0.1)
    p.add_argument('--l_pose', type=float, default=1.0)
    p.add_argument('--yaw_f', type=float, default=15.0)
    p.add_argument('--yaw_p_lo', type=float, default=30.0); p.add_argument('--yaw_p_hi', type=float, default=90.0)
    p.add_argument('--eval_every', type=int, default=500); p.add_argument('--eval_ids', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--smoke', action='store_true', help='few steps, report memory / speed')
    a = p.parse_args()

    import lpips
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False                             # benchmark workspaces OOM next to eval
    dev = torch.device('cuda')
    out = os.path.join(SCRIPT_DIR, 'results', 'discoft', a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=1)

    G0, D = load(dev)
    G = copy.deepcopy(G0)
    P = load_pose(dev)
    T = teacher(dev)
    T.transform(torch.zeros(1, 3, 112, 112, device=dev))               # lazy load
    T.model.requires_grad_(False)
    critics = [T.model] if a.critic == 'teacher' else [iresnet('iresnet50', dev), iresnet('iresnet34', dev)]
    cropper = Cropper(dev)
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval().requires_grad_(False)
    S = load_student(dev, a.student)
    if a.objective == 'hard':
        critics = []
    ev = Evaluator(a, dev, T, iresnet('iresnet50', dev) if a.critic == 'teacher' or not critics else critics[0], P,
                   cropper, lp, G0, S, D)
    log = open(os.path.join(out, 'log.jsonl'), 'a')

    def evaluate(step):
        G.eval()
        m, crops = ev(G)
        m['step'] = step
        log.write(json.dumps(m) + '\n'); log.flush()
        ev.grid(crops, os.path.join(out, f'grid_{step:05d}.png'))
        print(f'[eval {step}] student-teacher cos ' + ' '.join(f'{y}°:{m[f"st{y}"]:.3f}' for y in (0, 30, 60, 90)) +
              ' | teacher cos to original ' + ' '.join(f'{y}°:{m[f"src{y}"]:.3f}' for y in (0, 30, 60, 90)) +
              ' | D delta ' + ' '.join(f'{m[f"dD{y}"]:+.2f}' for y in (0, 60, 90)), flush=True)
        print(f'[eval {step}] teacher cos to frontal ' +
              ' '.join(f'{y}°:{m[f"tcos{y}"]:.3f}' for y in EVAL_YAWS[1:]) +
              f' | diff-id {m["tcos_diff_id"]:.3f} | critic 60° {m["ccos60"]:.3f} | yaw err 60/90 '
              f'{m["yawerr60"]:.1f}/{m["yawerr90"]:.1f} (bias {m["yawbias90"]:+.1f}) | sharp 0/60/90 '
              f'{m["sharp0"]:.2f}/{m["sharp60"]:.2f}/{m["sharp90"]:.2f} | lpips drift {m["lpips_frontal_vs_G0"]:.3f}',
              flush=True)
        G.train()
        del crops
        torch.cuda.empty_cache()
        return m

    if a.eval_only:
        evaluate(0)
        return

    params = trainable(G, a.train)
    print(f'trainable: {a.train}, {sum(p.numel() for p in params) / 1e6:.1f}M params', flush=True)
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.0, 0.99))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    jit = torch.Generator(device=dev).manual_seed(a.seed + 1)
    queues = [torch.zeros(0, 512, device=dev) for _ in critics]
    B = a.bs if a.objective == 'con' else 2 * a.bs                        # hard: one view per face, same compute
    if not a.smoke:
        evaluate(0)
    G.train()
    t0, hist = time.time(), []
    steps = 20 if a.smoke else a.steps
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        if a.objective == 'hard':
            lat = torch.randn(B, N_LAT, device=dev, generator=gen)
            noise = torch.randn(B, N_NOISE, device=dev, generator=gen)
            rot = torch.zeros(B, 3, device=dev)
            rot[:, 1] = torch.deg2rad((2 * torch.rand(B, device=dev, generator=gen) - 1) * a.max_yaw)
            img, coeff = G(lat, noise, rot, (0., 1., 0.), psi=1.0)
            r = rot_of(coeff)
            with torch.no_grad():
                img0, _ = G0(lat, noise, rot, (0., 1., 0.), psi=1.0)
                d0 = D(img0)
            js = jit.get_state()
            crop = cropper(img, r, jit)
            jit.set_state(js)                                           # same jitter for the G0 crop
            with torch.no_grad():
                crop0 = cropper(img0, r, jit)
                e_t0 = F.normalize(T.model((crop0 - 127.5) / 128).float(), dim=1)
                cos0 = (student_embed(S, crop0) * e_t0).sum(1)
            e_s = student_embed(S, crop)
            with torch.autocast('cuda', dtype=torch.float16):
                e_t = F.normalize(T.model((crop - 127.5) / 128).float(), dim=1)
            cos = (e_s * e_t).sum(1)
            l_hard = F.relu(cos - (cos0 - a.hard_delta)).mean() if a.hard_delta > 0 else cos.mean()
            l_id = F.relu(a.id_floor - (e_t * e_t0).sum(1)).mean() if a.l_id > 0 else torch.zeros((), device=dev)
            with torch.autocast('cuda', dtype=torch.float16):
                lpv = lp(F.avg_pool2d(img, 2), F.avg_pool2d(img0, 2)).float().view(-1)
            l_trust = F.relu(lpv - a.trust_margin).mean()
            l_real = F.relu(d0 - D(img)).mean()
            l_pose = ((torch.rad2deg(P(img)[:, :2] - r[:, :2]) / 10) ** 2).mean()
            loss = l_hard + a.l_trust * l_trust + a.l_real * l_real + a.l_pose * l_pose + a.l_id * l_id
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.append([loss.item(), cos.mean().item(), lpv.mean().item(), l_trust.item(), l_real.item(), l_pose.item()])
            if step % 50 == 0 or a.smoke:
                h = np.mean(hist[-50:], 0)
                print(f'step {step}  loss {h[0]:.3f}  st_cos {h[1]:.3f}  lpips {h[2]:.3f}  trust {h[3]:.4f}  '
                      f'real {h[4]:.3f}  pose {h[5]:.3f}  {(time.time() - t0) / step:.2f}s/it', flush=True)
            if not a.smoke and (step % a.eval_every == 0 or step == steps):
                evaluate(step)
                torch.save({'G': G.state_dict(), 'step': step, 'args': vars(a)}, os.path.join(out, 'G.pt'))
            continue
        lat, noise, rot = sample(B, a, dev, gen)
        img, coeff = G(lat, noise, rot, (0., 1., 0.), psi=1.0)
        r = rot_of(coeff)
        x_f, x_p = img[:B], img[B:]
        with torch.no_grad():
            img0, _ = G0(lat[:B], noise[:B], rot[:B], (0., 1., 0.), psi=1.0)
            crop0 = cropper(img0, r[:B], jit)
        crop = cropper(img, r, jit)
        l_con = l_anc_id = 0.0
        for c, net in enumerate(critics):
            e = embed(net, crop)
            e_f, e_p = e[:B], e[B:]
            e0 = embed(net, crop0).detach()
            if a.no_neg:
                l_con = l_con + (1 - (e_p * e_f.detach()).sum(1)).mean()
            else:
                keys = torch.cat([e_f.detach(), queues[c]])
                l_con = l_con + F.cross_entropy(e_p @ keys.T / a.tau, torch.arange(B, device=dev))
            l_anc_id = l_anc_id + (1 - (e_f * e0).sum(1)).mean()
            queues[c] = torch.cat([e0, queues[c]])[:a.queue]
        l_con, l_anc_id = l_con / len(critics), l_anc_id / len(critics)
        with torch.autocast('cuda', dtype=torch.float16):
            l_lp = lp(F.avg_pool2d(x_f, 2), F.avg_pool2d(img0, 2)).float().mean()
        l_anchor = l_lp + l_anc_id
        l_adv = F.softplus(-D(x_p)).mean() if a.l_adv > 0 else torch.zeros((), device=dev)
        pred = P(x_p)[:, :2]
        l_pose = ((torch.rad2deg(pred - r[B:, :2]) / 10) ** 2).mean()
        loss = l_con + a.l_anchor * l_anchor + a.l_adv * l_adv + a.l_pose * l_pose
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append([loss.item(), float(l_con), l_lp.item(), float(l_anc_id), l_adv.item(), l_pose.item()])
        if step % 50 == 0 or a.smoke:
            h = np.mean(hist[-50:], 0)
            print(f'step {step}  loss {h[0]:.3f}  con {h[1]:.3f}  lpips {h[2]:.3f}  anc_id {h[3]:.3f}  adv {h[4]:.3f}  '
                  f'pose {h[5]:.3f}  {(time.time() - t0) / step:.2f}s/it', flush=True)
        if not a.smoke and (step % a.eval_every == 0 or step == steps):
            evaluate(step)
            torch.save({'G': G.state_dict(), 'step': step, 'args': vars(a)}, os.path.join(out, 'G.pt'))
    if a.smoke:
        print(f'smoke: {(time.time() - t0) / steps:.2f}s/it, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')


if __name__ == '__main__':
    main()
