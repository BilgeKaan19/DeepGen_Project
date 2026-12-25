'''
Pose regressor P for DiscoFaceGAN fine-tuning (pose-preservation term): a ResNet-18 trained from scratch,
only on images from the frozen DiscoFaceGAN generator, with labels known by construction (the 3DMM rotation
fed to the generator). Yaw is forced ~ U(-max_yaw, max_yaw); pitch and roll come from the pose VAE, so the
labels cover the range fine-tuning asks for, including the large yaws the original model rarely produced.

    python disco_pose.py data  --n 120000            # torch port -> data/disco_pose/{img128.npy, rot.npy}
    python disco_pose.py train                       # -> checkpoints/disco_pose_r18.pt
    python disco_pose.py eval                        # error by |yaw| bucket on the held-out split

    from disco_pose import load_pose
    P = load_pose(dev)                               # P(img) with img = G output in [-1, 1] at 256 -> (B, 3) rad
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.path.join(SCRIPT_DIR, 'data', 'disco_pose')
CKPT = os.path.join(SCRIPT_DIR, 'checkpoints', 'disco_pose_r18.pt')
ROT = ['pitch', 'yaw', 'roll']                          # 3DMM rotation coefficient order (radians)


class PoseNet(nn.Module):
    '''input: generator output in [-1, 1], (B, 3, 256, 256) (any size; pooled/resized to 128) -> rotation (rad)'''
    def __init__(self):
        super().__init__()
        import torchvision
        self.net = torchvision.models.resnet18(num_classes=3)

    def forward(self, x):
        if x.shape[-1] == 256:
            x = F.avg_pool2d(x, 2)
        elif x.shape[-1] != 128:
            x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False, antialias=True)
        return self.net(x)


def load_pose(dev='cuda', path=CKPT):
    P = PoseNet()
    P.load_state_dict(torch.load(path, map_location='cpu')['model'])
    return P.to(dev).eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------- data
@torch.no_grad()
def cmd_data(a):
    from disco_torch import load, N_LAT, N_NOISE, C_ID, C_EXP
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda')
    G, _ = load(dev)
    os.makedirs(a.out, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(a.out, 'img128.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 128, 128))
    R = np.zeros((a.n, 3), np.float32)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        b = min(a.bs, a.n - s)
        lat = torch.randn(b, N_LAT, device=dev, generator=g)
        noise = torch.randn(b, N_NOISE, device=dev, generator=g)
        rot = torch.zeros(b, 3, device=dev)
        rot[:, 1] = torch.deg2rad((torch.rand(b, device=dev, generator=g) * 2 - 1) * a.max_yaw)
        img, coeff = G(lat, noise, rot, (0., 1., 0.), psi=a.psi)
        X[s:s + b] = ((F.avg_pool2d(img, 2) + 1) * 127.5).clamp(0, 255).round().byte().cpu().numpy()
        R[s:s + b] = coeff[:, C_ID + C_EXP:C_ID + C_EXP + 3].cpu().numpy()
        if (s // a.bs) % 200 == 0:
            print(f'{s + b}/{a.n}  {(s + b) / (time.time() - t0):.0f} img/s', flush=True)
    X.flush()
    np.save(os.path.join(a.out, 'rot.npy'), R)
    json.dump({'n': a.n, 'seed': a.seed, 'max_yaw': a.max_yaw, 'psi': a.psi, 'res': 128,
               'labels': 'rotation coefficients [pitch, yaw, roll] rad; yaw forced uniform, pitch/roll from VAE',
               'seconds': round(time.time() - t0)}, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    d = np.degrees(R)
    print(f'done {a.n} in {time.time() - t0:.0f}s; deg std pitch {d[:, 0].std():.1f} yaw {d[:, 1].std():.1f} roll {d[:, 2].std():.1f}')


# ---------------------------------------------------------------------------------------------- train
def augment(x, gen):
    '''x in [-1, 1], (B, 3, 128, 128): photometric + blur + small shift/scale, so P stays usable while the
    fine-tuned generator's images drift (sharper profiles, different textures)'''
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    x = x * (0.7 + 0.6 * r(B, 1, 1, 1)) + 0.3 * (r(B, 1, 1, 1) - 0.5)                  # contrast, brightness
    x = x * (0.9 + 0.2 * r(B, 3, 1, 1))                                                 # color balance
    gray = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where(r(B, 1, 1, 1) < 0.2, gray, x)
    sig = 0.1 + 1.4 * r(B)                                                              # blur sigma 0.1..1.5 px
    k = torch.arange(-3, 4, device=dev).float()
    ker = torch.exp(-k[None] ** 2 / (2 * sig[:, None] ** 2)); ker = ker / ker.sum(1, keepdim=True)
    blur = r(B) < 0.5
    if blur.any():
        xb = x[blur]
        kb = ker[blur]
        n = xb.shape[0]
        xb = xb.reshape(1, n * 3, 128, 128)
        kh = kb.repeat_interleave(3, 0)
        xb = F.conv2d(F.pad(xb, (3, 3, 0, 0), mode='reflect'), kh[:, None, None, :], groups=n * 3)
        xb = F.conv2d(F.pad(xb, (0, 0, 3, 3), mode='reflect'), kh[:, None, :, None], groups=n * 3)
        x = x.clone(); x[blur] = xb.reshape(n, 3, 128, 128)
    s = 1 + 0.1 * (r(B) - 0.5)                                                          # scale +-5%, shift +-4 px
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = s; theta[:, 1, 1] = s
    theta[:, :, 2] = (r(B, 2) - 0.5) * 2 * 4 / 64
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode='reflection', align_corners=False)
    x = x + 0.02 * torch.randn(x.shape, device=dev, generator=gen) * r(B, 1, 1, 1)
    return x.clamp(-1.2, 1.2)


def cmd_train(a):
    torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda')
    X = np.load(os.path.join(a.data, 'img128.npy'), mmap_mode='r')
    R = np.load(os.path.join(a.data, 'rot.npy'))
    n_tr = len(X) - a.n_val
    print(f'loading {n_tr} train images into RAM...', flush=True)
    Xtr = torch.from_numpy(np.ascontiguousarray(X[:n_tr]))
    Rtr = torch.from_numpy(R[:n_tr])
    Xva = torch.from_numpy(np.ascontiguousarray(X[n_tr:])).to(dev)
    Rva = torch.from_numpy(R[n_tr:]).to(dev)
    P = PoseNet().to(dev)
    opt = torch.optim.AdamW(P.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (n_tr // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device=dev).manual_seed(0)
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        P.train()
        perm = torch.randperm(n_tr)
        tot = 0.0
        for i in range(n_tr // a.bs):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            x = Xtr[idx].to(dev, non_blocking=True).float() / 127.5 - 1
            y = Rtr[idx].to(dev)
            x = augment(x, gen)
            with torch.autocast('cuda', dtype=torch.float16):
                out = P(x)
            loss = F.smooth_l1_loss(out.float(), y, beta=0.02)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); step += 1
        mae = evaluate(P, Xva, Rva)
        print(f'ep {ep + 1}/{a.epochs}  loss {tot / (n_tr // a.bs):.4f}  val MAE deg pitch {mae[0]:.2f} yaw {mae[1]:.2f} '
              f'roll {mae[2]:.2f}  {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({'model': P.state_dict(), 'args': vars(a), 'val_mae_deg': mae.tolist()}, a.out)
    print('->', a.out)


@torch.no_grad()
def predict(P, X, bs=512):
    P.eval()
    return torch.cat([P(X[s:s + bs].float() / 127.5 - 1) for s in range(0, len(X), bs)])


def evaluate(P, Xva, Rva):
    return torch.rad2deg((predict(P, Xva) - Rva).abs().mean(0)).cpu().numpy()


def cmd_eval(a):
    dev = torch.device('cuda')
    X = np.load(os.path.join(a.data, 'img128.npy'), mmap_mode='r')
    R = np.load(os.path.join(a.data, 'rot.npy'))
    Xva = torch.from_numpy(np.ascontiguousarray(X[-a.n_val:])).to(dev)
    Rva = torch.from_numpy(R[-a.n_val:]).to(dev)
    P = load_pose(dev, a.ckpt)
    err = torch.rad2deg(predict(P, Xva) - Rva).cpu().numpy()
    yaw = np.degrees(R[-a.n_val:, 1])
    print(f'held-out {a.n_val}: MAE deg ' + '  '.join(f'{k} {np.abs(err[:, i]).mean():.2f}' for i, k in enumerate(ROT)))
    print('by |yaw|:   n     yaw MAE  yaw bias  pitch MAE')
    for lo in range(0, 90, 15):
        m = (np.abs(yaw) >= lo) & (np.abs(yaw) < lo + 15)
        print(f'  {lo:2d}-{lo + 15:2d}°  {m.sum():5d}   {np.abs(err[m, 1]).mean():6.2f}   {(err[m, 1] * np.sign(yaw[m])).mean():+6.2f}'
              f'   {np.abs(err[m, 0]).mean():6.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('data'); s.add_argument('--n', type=int, default=120000); s.add_argument('--out', default=DATA)
    s.add_argument('--seed', type=int, default=21); s.add_argument('--max_yaw', type=float, default=90.0)
    s.add_argument('--psi', type=float, default=1.0); s.add_argument('--bs', type=int, default=64)
    s = sub.add_parser('train'); s.add_argument('--data', default=DATA); s.add_argument('--out', default=CKPT)
    s.add_argument('--epochs', type=int, default=12); s.add_argument('--bs', type=int, default=256)
    s.add_argument('--lr', type=float, default=2e-3); s.add_argument('--n_val', type=int, default=5000)
    s = sub.add_parser('eval'); s.add_argument('--data', default=DATA); s.add_argument('--ckpt', default=CKPT)
    s.add_argument('--n_val', type=int, default=5000)
    a = p.parse_args()
    {'data': cmd_data, 'train': cmd_train, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
