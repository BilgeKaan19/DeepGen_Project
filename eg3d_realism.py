'''
Realism distillation: teach EG3D to produce SDXL-refined-looking faces directly.

SDXL-Turbo refinement of EG3D renders (refine_faces.py) is the only change that has clearly closed the student's
pose gap (mix50_ref_gray 4.41+-0.10 vs ~5.1 raw, 3 seeds). It is slow and fixed-size. Here the look is moved into
the generator:

  * trainable: only EG3D's 2D super-resolution head (128 -> 512, 1.65M params) plus a new "capture code" branch;
    the mapping network, tri-plane backbone, decoder and volume renderer stay frozen, so geometry and the
    camera -> image relation are exactly the original model's (3D consistency is kept by construction up to SR).
  * capture code (architecture change): z_c ~ N(0, I_64) -> MLP -> offset added to the w that the SR layers see.
    SDXL output varies with the prompt (lighting, capture, jpeg); without it the SR head can only give one look per
    identity. The last layer is zero-initialised, so training starts from the exact original generator.
  * loss (unpaired -- SDXL changes identity, teacher cos refined-vs-source is only ~0.21, so paired regression
    would average to blur):
      - non-saturating GAN loss against a pose-conditioned discriminator trained on SDXL-refined EG3D crops
        (synthetic; no real photos anywhere), DiffAugment. Default D (--d_arch feat): frozen ImageNet ResNet-50
        features + trainable patch heads (Vision-aided / Projected GAN style), no R1 -- a from-scratch StyleGAN2 D
        (--d_arch sg2) with lazy R1 stayed at chance;
      - low-pass structure anchor: relu(LPIPS(blur(x), blur(x0)) - margin) to the original render at the same w and
        camera; margin = median of the same statistic between refined crops and their sources, i.e. "move as far
        as SDXL moves, no further".
  * the ArcFace teacher and the student are never used in training (teacher only for evaluation / embedding).

    python eg3d_realism.py train --name rd                         # -> results/realism/rd/
    python eg3d_realism.py eval  --name rd                         # metrics of the latest checkpoint
    python eg3d_realism.py generate --name rd --out data/eg3drd_128k --n 128000 --seed 5 --teacher_fp16
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eg3d_faces import EG3D, EG3D_DIR, EG3D_PKL, TEACHER, align, project, sample_pose

OUT = os.path.join(SCRIPT_DIR, 'results', 'realism')
LMK3D = os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'lmk3d.npy')
REAL = [('data/eg3d_64k_ref', 'data/eg3d_64k'), ('data/eg3d_64k_b_ref', 'data/eg3d_64k_b')]   # (refined, source)
N_HOLD = 4000                                   # last items of the first refined set: held out (KID / margin)
ZC = 64
POSE_SCALE = torch.tensor([math.radians(70.0), math.radians(16.0)])


# ---------------------------------------------------------------------------------------------- generator
class Capture(nn.Module):
    '''z_c -> offset of the SR-layer w (zero at init)'''
    def __init__(self, zc=ZC, w=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zc, 256), nn.LeakyReLU(0.2), nn.Linear(256, 256), nn.LeakyReLU(0.2),
                                 nn.Linear(256, w))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, zc):
        return self.net(zc)


class RealismG(nn.Module):
    '''frozen EG3D low-res renderer + trainable SR head (+ capture code)'''
    def __init__(self, dev, capture=True):
        super().__init__()
        self.E = EG3D(dev)
        self.sr = copy.deepcopy(self.E.G.superresolution).requires_grad_(True)
        self.cap = Capture().to(dev) if capture else None
        self.X3 = torch.as_tensor(np.load(LMK3D), device=dev)
        self.dev = dev

    def trainable(self):
        return list(self.sr.parameters()) + (list(self.cap.parameters()) if self.cap is not None else [])

    @torch.no_grad()
    def lowres(self, ws, cam):
        '''frozen part of TriPlaneGenerator.synthesis -> (rgb128, feat128)'''
        G = self.E.G
        c2w, K = cam[:, :16].view(-1, 4, 4), cam[:, 16:25].view(-1, 3, 3)
        R = G.neural_rendering_resolution
        ro, rd = G.ray_sampler(c2w, K, R)
        planes = G.backbone.synthesis(ws, noise_mode='const')
        planes = planes.view(len(planes), 3, 32, planes.shape[-2], planes.shape[-1])
        feat, _, _ = G.renderer(planes, G.decoder, ro, rd, G.rendering_kwargs)
        feat = feat.permute(0, 2, 1).reshape(len(ws), feat.shape[-1], R, R).contiguous()
        return feat[:, :3], feat

    def superres(self, rgb, feat, ws, zc=None, sr=None, cap=None):
        sr = sr or self.sr
        cap = self.cap if cap is None else cap
        if cap is not None and zc is not None:
            ws = ws.clone()
            ws[:, -1] = ws[:, -1] + cap(zc)
        return sr(rgb, feat, ws, noise_mode='none')

    def crop(self, img, cam):
        '''SR output in [-1,1] (B,3,512,512) -> aligned ArcFace crop in [0,1] (B,3,112,112)'''
        return align((img.clamp(-1, 1) + 1) / 2, project(cam, self.X3))

    def sample(self, b, g, max_yaw=70.0, pitch_std=8.0, psi=1.0):
        z = torch.randn(b, 512, generator=g).to(self.dev)
        yaw, pitch = sample_pose(b, g, max_yaw, pitch_std)
        zc = torch.randn(b, ZC, generator=g).to(self.dev)
        ws = self.E.mapping(z, psi)
        cam = self.E.cams(yaw, pitch)
        return ws, cam, zc, torch.stack([yaw, pitch], 1).to(self.dev)


def pose_c(pose):
    return pose / POSE_SCALE.to(pose.device)


# ---------------------------------------------------------------------------------------------- discriminator
class FeatD(nn.Module):
    '''Vision-aided / Projected-GAN style D: frozen ImageNet ResNet-50 (layer1..4) + trainable pose-conditioned patch
    heads (projection conditioning). A from-scratch StyleGAN2 D stayed at chance for 1000 steps (bs 8), while a
    linear probe on these frozen features separates EG3D from SDXL-refined crops at 99.9% (disjoint identities).'''
    CH = [256, 512, 1024, 2048]

    def __init__(self, dev, width=128):
        super().__init__()
        import torchvision
        bb = torchvision.models.resnet50(weights='DEFAULT').eval().requires_grad_(False).to(dev)
        self.__dict__['bb'] = bb                              # not a submodule: stays frozen / eval, not in state_dict
        self.heads = nn.ModuleList(nn.Sequential(nn.Conv2d(c, width, 1), nn.LeakyReLU(0.2),
                                                 nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2)) for c in self.CH)
        self.outs = nn.ModuleList(nn.Conv2d(width, 1, 1) for _ in self.CH)
        self.cemb = nn.ModuleList(nn.Sequential(nn.Linear(2, width), nn.LeakyReLU(0.2), nn.Linear(width, width)) for _ in self.CH)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(dev)

    def forward(self, x, c):
        '''x in [-1, 1] (any size), c (B, 2) -> (B,) logits'''
        x = F.interpolate((x + 1) / 2, size=224, mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        b = self.bb
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        out = 0
        for k, L in enumerate([b.layer1, b.layer2, b.layer3, b.layer4]):
            x = L(x)
            h = self.heads[k](x)
            logit = self.outs[k](h)[:, 0] + (h * self.cemb[k](c)[:, :, None, None]).sum(1) / math.sqrt(h.shape[1])
            out = out + logit.mean((1, 2))
        return out / 4


class FaceD(nn.Module):
    '''Same design on a frozen face-recognition network: IResNet-50 (the held-out critic, NOT the teacher, which is
    IResNet-100) -- patch heads on layer1..4 + a head on the 512-d embedding. The ImageNet-feature D matched SDXL's
    look (KID 5.7 -> 1.5) but not what helps: SDXL-refined faces are harder for the student (student-teacher cos
    0.61 vs 0.68; >45 deg 0.38 vs 0.50) while the distilled ones were not (0.67). This D compares the sets where
    face recognisers see them.'''
    CH = [64, 128, 256, 512]

    def __init__(self, dev, width=128):
        super().__init__()
        from disco_finetune import iresnet
        self.__dict__['bb'] = iresnet('iresnet50', dev)          # frozen, eval, not in state_dict
        self.heads = nn.ModuleList(nn.Sequential(nn.Conv2d(c, width, 1), nn.LeakyReLU(0.2),
                                                 nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2)) for c in self.CH)
        self.outs = nn.ModuleList(nn.Conv2d(width, 1, 1) for _ in self.CH)
        self.cemb = nn.ModuleList(nn.Sequential(nn.Linear(2, width), nn.LeakyReLU(0.2), nn.Linear(width, width)) for _ in range(5))
        self.ehead = nn.Sequential(nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, width), nn.LeakyReLU(0.2))
        self.eout = nn.Linear(width, 1)
        self.to(dev)

    def forward(self, x, c):
        '''x in [-1, 1] (any size; the crops are ArcFace-aligned), c (B, 2) -> (B,) logits'''
        x = F.interpolate(x, size=112, mode='bilinear', align_corners=False) * (127.5 / 128)   # (x255 - 127.5) / 128
        b = self.bb
        x = b.prelu(b.bn1(b.conv1(x)))
        out = 0
        for k, L in enumerate([b.layer1, b.layer2, b.layer3, b.layer4]):
            x = L(x)
            h = self.heads[k](x)
            out = out + (self.outs[k](h)[:, 0] + (h * self.cemb[k](c)[:, :, None, None]).sum(1) / math.sqrt(h.shape[1])).mean((1, 2))
        e = b.features(b.fc(torch.flatten(b.dropout(b.bn2(x)), 1)))
        h = self.ehead(F.normalize(e, dim=1) * math.sqrt(512))
        out = out + self.eout(h)[:, 0] + (h * self.cemb[4](c)).sum(1) / math.sqrt(h.shape[1])
        return out / 5


def make_D(dev, arch='feat', channel_base=16384):
    if arch == 'feat':
        return FeatD(dev)
    if arch == 'face':
        return FaceD(dev)
    sys.path.insert(0, EG3D_DIR)
    from training.networks_stylegan2 import Discriminator
    return Discriminator(c_dim=2, img_resolution=128, img_channels=3, channel_base=channel_base, channel_max=512,
                         mapping_kwargs={'num_layers': 2}).to(dev)


def d_in(crop01):
    return F.interpolate(crop01 * 2 - 1, size=128, mode='bilinear', align_corners=False)


def diffaug(x, gen):
    '''DiffAugment (color, translation, cutout), same params for the whole batch row; x in [-1,1]'''
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    x = x + (r(B, 1, 1, 1) - 0.5)
    m = x.mean(1, keepdim=True); x = (x - m) * (r(B, 1, 1, 1) * 2) + m
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * (r(B, 1, 1, 1) + 0.5) + m
    H = x.shape[-1]; s = H // 8
    tx = (r(B) * (2 * s + 1)).long() - s; ty = (r(B) * (2 * s + 1)).long() - s
    gy, gx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(H, device=dev), indexing='ij')
    gx = (gx[None] + tx[:, None, None]).clamp(-1, H); gy = (gy[None] + ty[:, None, None]).clamp(-1, H)
    xp = F.pad(x, (1, 1, 1, 1))
    x = xp[torch.arange(B, device=dev)[:, None, None], :, gy + 1, gx + 1].permute(0, 3, 1, 2)
    c = H // 2
    ox = (r(B) * (H + 1 - c % 2)).long(); oy = (r(B) * (H + 1 - c % 2)).long()
    gy, gx = torch.meshgrid(torch.arange(c, device=dev), torch.arange(c, device=dev), indexing='ij')
    gx = (gx[None] + ox[:, None, None] - c // 2).clamp(0, H - 1); gy = (gy[None] + oy[:, None, None] - c // 2).clamp(0, H - 1)
    mask = torch.ones(B, H, H, device=dev)
    mask[torch.arange(B, device=dev)[:, None, None], gy, gx] = 0
    return x * mask[:, None]


# ---------------------------------------------------------------------------------------------- data / metrics
class RealSet:
    '''SDXL-refined EG3D crops (uint8 112) + source pose; the first set's last N_HOLD items are held out'''
    def __init__(self):
        self.img, self.pose, self.src = [], [], []
        for ref, src in REAL:
            self.img.append(np.load(os.path.join(SCRIPT_DIR, ref, 'images.npy'), mmap_mode='r'))
            self.src.append(np.load(os.path.join(SCRIPT_DIR, src, 'images.npy'), mmap_mode='r'))
            self.pose.append(np.load(os.path.join(SCRIPT_DIR, src, 'pose.npy')))
        n0 = len(self.img[0])
        self.train_idx = [(0, i) for i in range(n0 - N_HOLD)] + [(1, i) for i in range(len(self.img[1]))]
        self.hold_idx = [(0, i) for i in range(n0 - N_HOLD, n0)]
        print(f'refined crops: {len(self.train_idx)} train, {len(self.hold_idx)} held out', flush=True)

    def batch(self, idx, dev, which='img'):
        arr = self.img if which == 'img' else self.src
        x = np.stack([arr[s][i] for s, i in idx])
        p = np.stack([self.pose[s][i] for s, i in idx])
        return (torch.from_numpy(x).to(dev).float() / 255., torch.from_numpy(p).to(dev).float())


def gblur(x, sigma=2.0):
    k = torch.arange(-6, 7, device=x.device).float()
    k = torch.exp(-k ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (6, 6, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, 6, 6), mode='reflect'), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def lp_struct(lp, a01, b01):
    '''low-pass LPIPS between two crops in [0,1]'''
    return lp(gblur(a01) * 2 - 1, gblur(b01) * 2 - 1).flatten()


class Inception:
    def __init__(self, dev):
        import torchvision
        m = torchvision.models.inception_v3(weights='DEFAULT', aux_logits=True)
        m.fc = nn.Identity()
        self.m = m.to(dev).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x01):
        x = F.interpolate(x01, size=299, mode='bilinear', align_corners=False)
        return self.m((x - self.mean) / self.std).double()


def kid(f1, f2, n_sub=50, m=1000, seed=0):
    '''unbiased KID (x1000), polynomial kernel, mean over subsets'''
    rng = np.random.RandomState(seed)
    d = f1.shape[1]
    vals = []
    for _ in range(n_sub):
        x = f1[rng.choice(len(f1), m, replace=False)]; y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append(((kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
                     - 2 * kxy.mean()).item())
    return 1000 * float(np.mean(vals))


class Evaluator:
    '''KID to held-out refined crops (Inception), 3D consistency + drift under the teacher (eval only),
    structure drift; fixed latents'''
    def __init__(self, G, real, lp, dev, n_kid=2000, n_id=48):
        from eg3d_faces import teacher
        self.G, self.lp, self.dev = G, lp, dev
        self.inc = Inception(dev)
        self.T = teacher(dev)
        from disco_finetune import load_student
        self.S = load_student(dev)
        hold = real.hold_idx[:n_kid]
        f = []
        for s in range(0, len(hold), 100):
            f.append(self.inc(real.batch(hold[s:s + 100], dev)[0]))
        self.f_hold = f = torch.cat(f)
        f2 = torch.cat([self.inc(real.batch(real.train_idx[s:s + 100], dev)[0]) for s in range(0, n_kid, 100)])
        self.kid_floor = kid(f2, self.f_hold)                     # refined vs refined
        g = torch.Generator().manual_seed(12345)
        self.lat = [G.sample(8, g) for _ in range(n_kid // 8)]
        gi = torch.Generator().manual_seed(777)
        z = torch.randn(n_id, 512, generator=gi).to(dev)
        self.ws_id = G.E.mapping(z, 1.0)
        self.zc_id = torch.randn(n_id, ZC, generator=gi).to(dev)
        self.yaws = [0, 30, 60]
        self.ref = None

    @torch.no_grad()
    def embed(self, crop):
        return F.normalize(self.T.transform((crop * 255).round()).float(), dim=1)

    @torch.no_grad()
    def __call__(self, sr=None, cap=None, use_zc=True):
        G = self.G
        feats, lps, crops0, sts, yaws = [], [], [], [], []
        for ws, cam, zc, pose in self.lat:
            rgb, feat = G.lowres(ws, cam)
            x = G.crop(G.superres(rgb, feat, ws, zc if use_zc else None, sr, cap), cam)
            x0 = G.crop(G.E.G.superresolution(rgb, feat, ws, noise_mode='none'), cam)
            feats.append(self.inc(x)); lps.append(lp_struct(self.lp, x, x0))
            u8 = (x * 255).round()
            sts.append((F.normalize(self.S((u8 / 255 - 0.5) / 0.5).float(), dim=1) * self.embed(x)).sum(1))
            yaws.append(pose[:, 0].abs())
            if len(crops0) < 2:
                crops0.append(x)
        m = {'kid': round(kid(torch.cat(feats), self.f_hold), 3), 'kid_floor': round(self.kid_floor, 3),
             'struct': round(torch.cat(lps).mean().item(), 4)}
        st, yw = torch.cat(sts), torch.rad2deg(torch.cat(yaws))
        m['st'] = round(st.mean().item(), 3); m['st45'] = round(st[yw > 45].mean().item(), 3)   # SDXL set: 0.610 / 0.377
        E = {}
        for y in self.yaws:
            es, e0 = [], []
            for s in range(0, len(self.ws_id), 8):
                ws = self.ws_id[s:s + 8]
                cam = G.E.cams(torch.full((len(ws),), math.radians(y)), torch.zeros(len(ws)))
                rgb, feat = G.lowres(ws, cam)
                es.append(self.embed(G.crop(G.superres(rgb, feat, ws, self.zc_id[s:s + 8] if use_zc else None, sr, cap), cam)))
                e0.append(self.embed(G.crop(G.E.G.superresolution(rgb, feat, ws, noise_mode='none'), cam)))
            E[y] = (torch.cat(es), torch.cat(e0))
        for y in self.yaws[1:]:
            m[f'cons{y}'] = round((E[y][0] * E[0][0]).sum(1).mean().item(), 3)            # same id, yaw vs frontal
        e = E[0][0]
        C = e @ e.T
        m['diff_id'] = round(C[~torch.eye(len(e), dtype=torch.bool, device=e.device)].mean().item(), 3)
        m['id_to_G0'] = round(np.mean([(E[y][0] * E[y][1]).sum(1).mean().item() for y in self.yaws]), 3)
        m['_grid'] = torch.cat(crops0)[:16]
        return m


def save_grid(t, path, nrow=8):
    from PIL import Image
    t = (t.clamp(0, 1) * 255).byte().cpu()
    B, C, H, W = t.shape
    rows = (B + nrow - 1) // nrow
    canvas = torch.zeros(C, rows * H, nrow * W, dtype=torch.uint8)
    for i in range(B):
        canvas[:, (i // nrow) * H:(i // nrow + 1) * H, (i % nrow) * W:(i % nrow + 1) * W] = t[i]
    Image.fromarray(canvas.permute(1, 2, 0).numpy()).save(path)


def fmt(m):
    return ' '.join(f'{k} {v}' for k, v in m.items() if not k.startswith('_'))


@torch.no_grad()
def margin_stat(real, lp, dev, n=2000):
    '''LPIPS(blur(refined), blur(source)) over held-out pairs: how far SDXL moves the low-pass structure'''
    vals = []
    for s in range(0, n, 100):
        idx = real.hold_idx[s:s + 100]
        a = real.batch(idx, dev)[0]; b = real.batch(idx, dev, 'src')[0]
        vals.append(lp_struct(lp, a, b))
    v = torch.cat(vals).cpu().numpy()
    return {'median': float(np.median(v)), 'mean': float(v.mean()), 'p25': float(np.percentile(v, 25)),
            'p75': float(np.percentile(v, 75))}


# ---------------------------------------------------------------------------------------------- train
def cmd_train(a):
    import lpips
    torch.backends.cudnn.benchmark = False
    dev = torch.device('cuda')
    out = os.path.join(OUT, a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=1)
    G = RealismG(dev, capture=not a.no_capture)
    real = RealSet()
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval().requires_grad_(False)
    ms_path = os.path.join(OUT, 'margin_stat.json')
    if not os.path.isfile(ms_path):
        json.dump(margin_stat(real, lp, dev), open(ms_path, 'w'), indent=1)
    ms = json.load(open(ms_path))
    margin = a.margin if a.margin is not None else ms['median'] * a.margin_scale
    print(f'SDXL low-pass LPIPS refined vs source: median {ms["median"]:.4f} (p25 {ms["p25"]:.4f}, p75 {ms["p75"]:.4f})'
          f' -> anchor margin {margin:.4f}', flush=True)
    D = make_D(dev, a.d_arch)
    sr_ema = copy.deepcopy(G.sr).requires_grad_(False)
    cap_ema = copy.deepcopy(G.cap).requires_grad_(False) if G.cap is not None else None
    optG = torch.optim.Adam(G.trainable(), lr=a.lr_g, betas=(0.0, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=a.lr_dfeat if a.d_arch in ('feat', 'face') else a.lr_d, betas=(0.0, 0.99))
    t = torch.randn(8, 8, device=dev, requires_grad=True)   # create the backward thread's cuBLAS handle now: after
    (t @ t).sum().backward()                                 # the 2k-sample eval the cache leaves it no memory
    ev = Evaluator(G, real, lp, dev, n_kid=a.n_kid)
    log = open(os.path.join(out, 'log.txt'), 'a')

    def evaluate(step):
        m = ev(sr_ema, cap_ema)
        save_grid(m.pop('_grid'), os.path.join(out, f'grid_{step:06d}.png'))
        line = f'[eval {step}] {fmt(m)}'
        print(line, flush=True); log.write(line + '\n'); log.flush()
        torch.cuda.empty_cache()
        return m

    if a.smoke:
        a.steps, a.eval_every = 20, 10
    m0 = ev(G.E.G.superresolution, None, use_zc=False)
    save_grid(m0.pop('_grid'), os.path.join(out, 'grid_G0.png'))
    line = f'[eval G0] {fmt(m0)}'
    print(line, flush=True); log.write(line + '\n'); log.flush()
    torch.cuda.empty_cache()

    g = torch.Generator().manual_seed(a.seed)
    ga = torch.Generator(device=dev).manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    t0, hist = time.time(), []
    for step in range(1, a.steps + 1):
        # ---- D step
        ws, cam, zc, pose = G.sample(a.bs, g)
        rgb, feat = G.lowres(ws, cam)
        with torch.no_grad():
            fake = G.crop(G.superres(rgb, feat, ws, zc), cam)
        idx = [real.train_idx[i] for i in rng.randint(len(real.train_idx), size=a.bs)]
        xr, pr = real.batch(idx, dev)
        r1 = a.r1_every > 0 and step % a.r1_every == 0
        xr_in = d_in(xr).detach().requires_grad_(r1)
        lr_ = D(diffaug(xr_in, ga), pose_c(pr))
        lf_ = D(diffaug(d_in(fake), ga), pose_c(pose))
        lossD = F.softplus(lf_).mean() + F.softplus(-lr_).mean()
        if r1:
            grad, = torch.autograd.grad(lr_.sum(), xr_in, create_graph=True)
            lossD = lossD + a.r1_gamma / 2 * grad.square().sum((1, 2, 3)).mean() * a.r1_every
        optD.zero_grad(set_to_none=True); lossD.backward(); optD.step()
        # ---- G step
        if step > a.d_warmup:                          # reuses the frozen low-res render of the D step (fresh z_c)
            zc = torch.randn(a.bs, ZC, generator=g).to(dev)
            x = G.crop(G.superres(rgb, feat, ws, zc), cam)
            with torch.no_grad():
                x0 = G.crop(G.E.G.superresolution(rgb, feat, ws, noise_mode='none'), cam)
            adv = F.softplus(-D(diffaug(d_in(x), ga), pose_c(pose))).mean()
            st = lp_struct(lp, x, x0)
            anc = F.relu(st - margin).mean()
            lossG = adv + a.l_anchor * anc
            optG.zero_grad(set_to_none=True); lossG.backward(); optG.step()
            with torch.no_grad():
                for p, q in zip(sr_ema.parameters(), G.sr.parameters()):
                    p.lerp_(q, 1 - a.ema)
                if cap_ema is not None:
                    for p, q in zip(cap_ema.parameters(), G.cap.parameters()):
                        p.lerp_(q, 1 - a.ema)
            hist.append([lossD.item(), adv.item(), st.mean().item(), anc.item(), lr_.mean().item(), lf_.mean().item()])
        if step % a.log_every == 0 and hist:
            h = np.mean(hist, 0); hist = []
            print(f'step {step}  D {h[0]:.3f}  G_adv {h[1]:.3f}  struct {h[2]:.4f}  anchor {h[3]:.4f}  '
                  f'D(real) {h[4]:+.2f} D(fake) {h[5]:+.2f}  {(time.time() - t0) / step:.2f}s/step', flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
            torch.save({'sr': sr_ema.state_dict(), 'cap': cap_ema.state_dict() if cap_ema is not None else None,
                        'D': D.state_dict(), 'step': step, 'margin': margin, 'args': vars(a)},
                       os.path.join(out, 'ckpt.pt'))
    print('done', flush=True)


def load_trained(name, dev):
    ck = torch.load(os.path.join(OUT, name, 'ckpt.pt'), map_location='cpu')
    G = RealismG(dev, capture=ck['cap'] is not None)
    G.sr.load_state_dict(ck['sr']); G.sr.requires_grad_(False).eval()
    if G.cap is not None:
        G.cap.load_state_dict(ck['cap']); G.cap.requires_grad_(False).eval()
    return G, ck


def cmd_eval(a):
    import lpips
    dev = torch.device('cuda')
    G, ck = load_trained(a.name, dev)
    real = RealSet()
    lp = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval().requires_grad_(False)
    ev = Evaluator(G, real, lp, dev, n_kid=a.n_kid)
    m = ev(); m.pop('_grid')
    print(f'[{a.name} step {ck["step"]}] {fmt(m)}')
    if G.cap is not None:
        m = ev(use_zc=False); m.pop('_grid')
        print(f'[{a.name} step {ck["step"]}, z_c = 0] {fmt(m)}')


# ---------------------------------------------------------------------------------------------- generate
@torch.no_grad()
def cmd_generate(a):
    '''same layout as eg3d_faces.py generate (images, teacher_emb, w, pose, meta), fresh latents'''
    from eg3d_faces import teacher
    dev = torch.device('cuda')
    G, ck = load_trained(a.name, dev)
    T = teacher(dev)
    os.makedirs(a.out, exist_ok=True)
    mm = np.lib.format.open_memmap
    IMG = mm(os.path.join(a.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 112, 112))
    EMB = mm(os.path.join(a.out, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(a.n, 512))
    W = mm(os.path.join(a.out, 'w.npy'), mode='w+', dtype=np.float32, shape=(a.n, 512))
    POSE = np.zeros((a.n, 2), np.float32)
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        b = min(a.bs, a.n - s)
        ws, cam, zc, pose = G.sample(b, g, a.max_yaw, a.pitch_std, a.psi)
        rgb, feat = G.lowres(ws, cam)
        crop = G.crop(G.superres(rgb, feat, ws, zc), cam)
        u8 = (crop * 255).round().clamp(0, 255).byte()
        with torch.autocast('cuda', dtype=torch.float16, enabled=a.teacher_fp16):
            emb = T.transform(u8.float()).float()
        IMG[s:s + b] = u8.cpu().numpy(); EMB[s:s + b] = emb.cpu().numpy(); POSE[s:s + b] = pose.cpu().numpy()
        if (s // a.bs) % 500 == 0:
            print(f'   {s + b}/{a.n}  {(s + b) / max(time.time() - t0, 1e-6):.1f} img/s', flush=True)
    IMG.flush(); EMB.flush(); W.flush()
    np.save(os.path.join(a.out, 'pose.npy'), POSE)
    json.dump({'format_version': 1, 'n': a.n, 'done': a.n, 'complete': True, 'source': 'eg3d_realism',
               'generator': os.path.join(OUT, a.name, 'ckpt.pt'), 'step': ck['step'], 'pkl': EG3D_PKL, 'psi': a.psi,
               'max_yaw_deg': a.max_yaw, 'pitch_std_deg': a.pitch_std, 'seed': a.seed, 'bs': a.bs,
               'teacher_fp16': a.teacher_fp16, 'image_size': 112, 'w_dim': 512, 'teacher_checkpoint': TEACHER,
               'seconds': round(time.time() - t0, 1), 'created': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'{a.n} realism-distilled EG3D faces -> {a.out} ({a.n / (time.time() - t0):.1f} img/s incl. teacher)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('train'); s.add_argument('--name', required=True)
    s.add_argument('--steps', type=int, default=12000); s.add_argument('--bs', type=int, default=8)
    s.add_argument('--lr_g', type=float, default=2e-3); s.add_argument('--lr_d', type=float, default=2e-3)   # equalized-lr nets
    s.add_argument('--r1_gamma', type=float, default=0.0); s.add_argument('--r1_every', type=int, default=16)
    s.add_argument('--l_anchor', type=float, default=10.0)
    s.add_argument('--margin', type=float, default=None, help='anchor margin (default: SDXL median x margin_scale)')
    s.add_argument('--margin_scale', type=float, default=1.0)
    s.add_argument('--d_arch', choices=['feat', 'face', 'sg2'], default='feat')
    s.add_argument('--lr_dfeat', type=float, default=2e-4, help='D lr for --d_arch feat (plain conv heads)')
    s.add_argument('--no_capture', action='store_true'); s.add_argument('--d_warmup', type=int, default=500)
    s.add_argument('--ema', type=float, default=0.999); s.add_argument('--seed', type=int, default=0)
    s.add_argument('--n_kid', type=int, default=2000)
    s.add_argument('--log_every', type=int, default=100); s.add_argument('--eval_every', type=int, default=1000)
    s.add_argument('--smoke', action='store_true')
    s = sub.add_parser('eval'); s.add_argument('--name', required=True); s.add_argument('--n_kid', type=int, default=2000)
    s = sub.add_parser('generate'); s.add_argument('--name', required=True); s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=128000); s.add_argument('--seed', type=int, default=5)
    s.add_argument('--bs', type=int, default=8); s.add_argument('--psi', type=float, default=1.0)
    s.add_argument('--max_yaw', type=float, default=70.0); s.add_argument('--pitch_std', type=float, default=8.0)
    s.add_argument('--teacher_fp16', action='store_true')
    a = p.parse_args()
    {'train': cmd_train, 'eval': cmd_eval, 'generate': cmd_generate}[a.cmd](a)


if __name__ == '__main__':
    main()
