'''Differentiable (yaw, age) regressor trained on the generator dataset's own labels.
Because it is fitted to labels.csv, "age 60" means the same thing to the discriminator (which sees the labels) and to
the attribute loss, whichever labeller was used. Input: our 112x112 student crop in [0,1].
    python c2/attr_net.py --data data/ffhq256 --out results/c2/attr_net.pt
'''
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for q in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if q not in sys.path: sys.path.insert(0, q)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.Crop import Crop_and_resize


class AttrNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import resnet18
        self.f = resnet18(weights='IMAGENET1K_V1' if pretrained else None); self.f.fc = nn.Linear(512, 2)
        self.register_buffer('m', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); self.register_buffer('s', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x01):
        o = self.f((x01 - self.m) / self.s); return o[:, 0] * 45., o[:, 1] * 25. + 35.


def load(path, dev):
    m = AttrNet(); m.load_state_dict(torch.load(path, map_location='cpu')['net']); return m.to(dev).eval().requires_grad_(False)


def jitter(x):
    '''random shift, brightness / contrast, blur or low-res, grayscale (batch on GPU, differentiable)'''
    B = len(x); P = F.pad(x, (6, 6, 6, 6), mode='replicate'); i, j = np.random.randint(0, 13, 2); x = P[:, :, i:i + 112, j:j + 112]
    u = lambda *s: torch.rand(B, *s, device=x.device)
    x = (x - .5) * (.75 + .5 * u(1, 1, 1)) + .5 + .2 * (u(1, 1, 1) - .5) + .08 * (u(3, 1, 1) - .5)
    x = torch.where(u(1, 1, 1) < .15, x.mean(1, keepdim=True).expand_as(x), x)
    if np.random.rand() < .3: x = F.interpolate(F.interpolate(x, size=int(np.random.randint(40, 100)), mode='bilinear', antialias=True), size=112, mode='bilinear')
    return x


if __name__ == '__main__':
    from data import FaceData, to01, cells
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=8000); p.add_argument('--bs', type=int, default=128); p.add_argument('--lr', type=float, default=5e-4)
    a = p.parse_args(); dev = torch.device('cuda'); torch.manual_seed(0); np.random.seed(0)
    D = FaceData(a.data); ho = np.random.default_rng(1).random(len(D.X)) < .05
    keep = ~ho[D.idx]; te = D.idx[~keep]; D.idx = D.idx[keep]; D.r = D.r[keep]; D.cdf = np.cumsum(D.r / D.r.sum())
    C = np.empty((len(D.X), 3, 112, 112), np.uint8)                       # crop once, then train from RAM
    for s in range(0, len(C), 512): C[s:s + 512] = (Crop_and_resize(to01(torch.from_numpy(D.X[s:s + 512].copy()), dev)) * 255).round().byte().cpu().numpy()
    D.X = C; net = AttrNet(True).to(dev).train(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps)

    @torch.no_grad()
    def test():
        net.eval(); P = [torch.stack(net(to01(torch.from_numpy(C[te[s:s + 512]]), dev)), 1).cpu() for s in range(0, len(te), 512)]; net.train()
        P = torch.cat(P).numpy(); y, g = D.yaw[te], D.age[te]; ey, ea = np.abs(P[:, 0] - y), np.abs(P[:, 1] - g)
        r = dict(yaw_mae=ey.mean(), age_mae=ea.mean(), yaw_mae_gt30=ey[np.abs(y) > 30].mean(), age_mae_gt65=ea[g > 65].mean(), age_mae_lt13=ea[g < 13].mean())
        return {k: round(float(v), 2) for k, v in r.items()}
    for it in range(1, a.steps + 1):
        x, y, g = D.batch(a.bs); y, g = y.to(dev), g.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): py, pa = net(jitter(to01(x, dev)))
        l = F.smooth_l1_loss(py.float() / 10, y / 10) + F.smooth_l1_loss(pa.float() / 7, g / 7)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if it % 1000 == 0: print(it, round(l.item(), 4), json.dumps(test()), flush=True)
    r = test(); os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(dict(net=net.state_dict(), held_out=r, args=vars(a)), a.out); print('saved', r)
