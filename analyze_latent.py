'''
Analysis of StyleGAN2's Z and W spaces for SynthDistill: which W directions change identity,
which only change nuisance factors (pose, light, expression, ...), and which ones make the
student disagree with the teacher.

Parts (all written to --out):
  A  geometry       Z vs W statistics, PCA spectrum of W, effective dimension, how far the
                    original re-sampling noise N(0, I) pushes w off the W distribution
  B  sweeps         move along PCA directions / random directions, overall and per style-layer
                    group (coarse 0-3, middle 4-7, fine 8-13); teacher identity change vs pixel change
  C  identity       Jacobian of the (normalised) teacher embedding w.r.t. w -> identity metric M;
                    identity-sensitive and identity-invariant ("nuisance") W subspaces, per-layer sensitivity
  D  learning       for the original re-sampling and candidate direction families, at matched step
                    size: how much harder the sample gets for a trained student (distillation loss),
                    how much identity changes, and how realistic it stays (StyleGAN discriminator,
                    Mahalanobis distance in W)
  E  grids          image grids of the directions

Outputs: report.json (all numbers), directions.npz (mean, cov, PCA basis, identity metric and
eigenbases -> usable as re-sampling strategies), fig_*.png, grid_*.png.

    python analyze_latent.py --out results/latent_analysis
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import json
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.stylegan_utils import load_stylegan
from src.Crop import Crop_and_resize

GROUPS = {'coarse (0-3)': slice(0, 4), 'middle (4-7)': slice(4, 8), 'fine (8-13)': slice(8, 14)}


# --------------------------------------------------------------------------- helpers
class Models:
    def __init__(self, args, device):
        self.device = device
        self.G = load_stylegan(args.stylegan_repo, args.stylegan_pkl, device, args.stylegan_ref_ops)
        with open(args.stylegan_pkl, 'rb') as f:
            self.D = pickle.load(f)['D'].eval().to(device)
        for p in list(self.G.parameters()) + list(self.D.parameters()):
            p.requires_grad_(False)
        from src.ArcFace import get_FaceRecognition_transformer
        self.teacher = get_FaceRecognition_transformer(device, checkpoint_path=args.teacher_checkpoint)
        self.teacher.transform(torch.zeros(1, 3, 112, 112, device=device))  # load weights
        from src.Network import LightNetwork
        self.student = LightNetwork('tinynet_a', pretrained=False)
        self.student.load_state_dict(torch.load(args.student, map_location='cpu'))
        self.student.eval().to(device)
        for p in self.student.parameters():
            p.requires_grad_(False)
        self.num_ws = self.G.num_ws

    def broadcast(self, w):
        return w.unsqueeze(1).repeat(1, self.num_ws, 1)

    def render(self, ws, noise_mode='const'):
        """ws (N, num_ws, 512) -> (raw 256 image in [-1,1], aligned 112 face in [0,1]); differentiable."""
        raw = self.G.synthesis(ws, noise_mode=noise_mode)
        face = Crop_and_resize((torch.clamp(raw, -1, 1) + 1) / 2.0)
        return raw, face

    def t_emb(self, face):
        return self.teacher.transform(face * 255.)

    def s_emb(self, face):
        return self.student((face - 0.5) / 0.5)

    def d_score(self, raw):
        return self.D(torch.clamp(raw, -1, 1), None).squeeze(1)

    @torch.no_grad()
    def measure(self, ws_a, ws_b, bs=32, noise_mode='const'):
        """Per-sample: teacher cos(a,b), mean |pixel| change, student-teacher MSE and cos on b, D score on b."""
        out = {k: [] for k in ('id_cos', 'pix', 'mse', 'st_cos', 'D')}
        for s in range(0, len(ws_a), bs):
            _, fa = self.render(ws_a[s:s+bs], noise_mode)
            rb, fb = self.render(ws_b[s:s+bs], noise_mode)
            ta, tb = self.t_emb(fa), self.t_emb(fb)
            sb = self.s_emb(fb)
            out['id_cos'].append(F.cosine_similarity(ta, tb))
            out['pix'].append((fa - fb).abs().mean((1, 2, 3)))
            out['mse'].append(((sb - tb) ** 2).mean(1))
            out['st_cos'].append(F.cosine_similarity(sb, tb))
            out['D'].append(self.d_score(rb))
        return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def summary(m):
    return {k: float(np.mean(v)) for k, v in m.items()}


def mahalanobis(w, mean, prec):
    d = w - mean
    return torch.sqrt(((d @ prec) * d).sum(1))


# --------------------------------------------------------------------------- A
def part_a(M, args, out, rep):
    print('A: geometry of Z and W')
    g = torch.Generator(device=M.device).manual_seed(0)
    Z, W = [], []
    with torch.no_grad():
        for _ in range(args.n_stats // 10000):
            z = torch.randn(10000, M.G.z_dim, device=M.device, generator=g)
            Z.append(z)
            W.append(M.G.mapping(z, None, truncation_psi=1.0)[:, 0].double())
    Z, W = torch.cat(Z).double(), torch.cat(W)
    mean = W.mean(0)
    cov = torch.cov(W.T)
    lam, U = torch.linalg.eigh(cov)
    lam, U = lam.flip(0).clamp_min(1e-12), U.flip(1)          # descending
    prec = torch.linalg.inv(cov + 1e-8 * torch.eye(512, dtype=cov.dtype, device=cov.device))

    def kurt(X):
        Xc = (X - X.mean(0)) / X.std(0)
        return (Xc ** 4).mean(0) - 3

    cum = (lam.cumsum(0) / lam.sum()).cpu().numpy()
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    # off-manifold-ness of the original re-sampling: w + c * coef * N(0, I)
    w = W[:20000]
    d_w = mahalanobis(w, mean, prec)
    off = {}
    for coef in (0.25, 0.5, 0.75, 1.0):
        w2 = w + coef * torch.randn_like(w)
        off[str(coef)] = float(mahalanobis(w2, mean, prec).median())
    lam_np = lam.cpu().numpy()
    rep['A'] = {
        'z_dim_std_mean': float(Z.std(0).mean()), 'w_dim_std_mean': float(W.std(0).mean()),
        'w_dim_std_min_max': [float(W.std(0).min()), float(W.std(0).max())],
        'w_total_variance': float(lam.sum()), 'w_norm_mean': float(W.norm(dim=1).mean()),
        'w_mean_norm': float(mean.norm()),
        'z_excess_kurtosis_mean': float(kurt(Z).mean()), 'w_excess_kurtosis_mean': float(kurt(W).mean()),
        'w_effective_dim_participation_ratio': pr,
        'w_pcs_for_50_80_90_95_99pct_variance': [int(np.searchsorted(cum, q) + 1) for q in (.5, .8, .9, .95, .99)],
        'w_pc_std_first10': np.sqrt(lam_np[:10]).round(3).tolist(),
        'w_pc_std_at_50_100_200_300_511': [float(np.sqrt(lam_np[i])) for i in (50, 100, 200, 300, 511)],
        'isotropic_noise_var_over_w_var_pc1_pc50_pc200_pc511':
            [float(1 / lam_np[i]) for i in (0, 49, 199, 511)],
        'mahalanobis_median_real_w': float(d_w.median()),
        'mahalanobis_median_after_isotropic_noise': off,
        'mahalanobis_expected_for_gaussian_512d': float(np.sqrt(512)),
    }
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(np.arange(1, 513), lam_np, label='W variance per PC')
    ax[0].axhline(1.0, color='r', ls='--', label='variance of N(0,I) re-sampling noise')
    ax[0].set_xlabel('PC'); ax[0].set_ylabel('variance'); ax[0].legend(); ax[0].set_title('W PCA spectrum')
    ax[1].plot(np.arange(1, 513), cum); ax[1].set_xlabel('# PCs'); ax[1].set_ylabel('cum. variance')
    ax[1].set_title(f'cumulative variance (eff. dim = {pr:.0f})'); ax[1].grid(alpha=.3)
    ax[2].hist(kurt(W).cpu().numpy(), 60, alpha=.7, label='W'); ax[2].hist(kurt(Z).cpu().numpy(), 60, alpha=.7, label='Z')
    ax[2].set_title('per-dimension excess kurtosis'); ax[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_A_geometry.png'), dpi=110); plt.close(fig)
    return mean.float(), cov.float(), lam.float(), U.float(), prec.float()


# --------------------------------------------------------------------------- B
def part_b(M, args, out, rep, w0, lam, U):
    print('B: direction sweeps (PCA vs random, per layer group)')
    K = args.n_pcs
    n = len(w0)
    sig = lam.sqrt()
    g = torch.Generator(device=M.device).manual_seed(1)
    R = F.normalize(torch.randn(K, 512, device=M.device, generator=g), dim=1)
    res = {'pca_natural_3sigma': [], 'pca_fixed_L': [], 'random_fixed_L': []}
    base = M.broadcast(w0)

    def shifted(d, layers=slice(None)):
        ws = base.clone()
        ws[:, layers] += d
        return ws

    for k in range(K):
        for key, d in (('pca_natural_3sigma', 3 * sig[k] * U[:, k]), ('pca_fixed_L', args.L * U[:, k]),
                       ('random_fixed_L', args.L * R[k])):
            m = [summary(M.measure(base, shifted(s * d))) for s in (1, -1)]
            res[key].append({q: (m[0][q] + m[1][q]) / 2 for q in m[0]})
    layer = {gname: {'pca': [], 'random': []} for gname in GROUPS}
    for k in range(args.n_layer_pcs):
        for gname, sl in GROUPS.items():
            for kind, d in (('pca', args.L * U[:, k]), ('random', args.L * R[k])):
                m = [summary(M.measure(base, shifted(s * d, sl))) for s in (1, -1)]
                layer[gname][kind].append({q: (m[0][q] + m[1][q]) / 2 for q in m[0]})
    noise_only = summary(M.measure(base, base, noise_mode='random'))  # same w, different noise maps
    rep['B'] = {
        'L': args.L, 'n_faces': n,
        'pca_natural_3sigma_id_cos_first10': [round(r['id_cos'], 3) for r in res['pca_natural_3sigma'][:10]],
        'pca_fixed_L_id_cos_first10': [round(r['id_cos'], 3) for r in res['pca_fixed_L'][:10]],
        'pca_fixed_L_id_cos_mean_pc1_10_11_40': [float(np.mean([r['id_cos'] for r in res['pca_fixed_L'][:10]])),
                                                 float(np.mean([r['id_cos'] for r in res['pca_fixed_L'][10:]]))],
        'random_fixed_L_id_cos_mean': float(np.mean([r['id_cos'] for r in res['random_fixed_L']])),
        'pca_fixed_L_pix_mean': float(np.mean([r['pix'] for r in res['pca_fixed_L']])),
        'random_fixed_L_pix_mean': float(np.mean([r['pix'] for r in res['random_fixed_L']])),
        'layer_groups': {gname: {kind: {q: float(np.mean([r[q] for r in v[kind]])) for q in ('id_cos', 'pix', 'D', 'mse')}
                                 for kind in v} for gname, v in layer.items()},
        'same_w_new_noise': noise_only,
        'per_pc': {key: v for key, v in res.items()},
    }
    ks = np.arange(1, K + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(ks, [1 - r['id_cos'] for r in res['pca_natural_3sigma']], 'o-')
    ax[0].set_title('identity change (1 - teacher cos) for a 3σ move along PC k'); ax[0].set_xlabel('PC')
    ax[1].plot(ks, [1 - r['id_cos'] for r in res['pca_fixed_L']], 'o-', label=f'PC k, |step|={args.L}')
    ax[1].plot(ks, [1 - r['id_cos'] for r in res['random_fixed_L']], 'x-', label='random direction')
    ax[1].set_title('identity change per fixed step length'); ax[1].legend(); ax[1].set_xlabel('PC / random #')
    ax[2].scatter([r['pix'] for r in res['pca_fixed_L']], [1 - r['id_cos'] for r in res['pca_fixed_L']], label='PCA')
    ax[2].scatter([r['pix'] for r in res['random_fixed_L']], [1 - r['id_cos'] for r in res['random_fixed_L']], marker='x', label='random')
    for gname in GROUPS:
        v = layer[gname]['pca']
        ax[2].scatter([r['pix'] for r in v], [1 - r['id_cos'] for r in v], marker='^', label=f'PCA, {gname} only')
    ax[2].set_xlabel('mean |pixel change|'); ax[2].set_ylabel('1 - teacher cos'); ax[2].legend(fontsize=7)
    ax[2].set_title('identity vs appearance change')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_B_sweeps.png'), dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- C
def part_c(M, args, out, rep, w0, cov, lam, U):
    print('C: identity Jacobian')
    n = args.n_jac
    J_all = []          # (n, 512 out, num_ws, 512 in)
    Mapp = torch.zeros(512, 512, dtype=torch.float64)      # appearance metric (pixels of the aligned face)
    g = torch.Generator(device=M.device).manual_seed(7)
    for s in range(0, n, args.jac_bs):
        w = w0[s:s+args.jac_bs]
        ws = M.broadcast(w).detach().requires_grad_(True)
        _, face = M.render(ws)
        e = F.normalize(M.t_emb(face), dim=1)
        J = torch.empty(len(w), 512, M.num_ws, 512, device=M.device)
        for j in range(512):
            gr, = torch.autograd.grad(e[:, j].sum(), ws, retain_graph=True)
            J[:, j] = gr
        # J_pix^T J_pix estimated with random projections: E[(J^T r)(J^T r)^T] = J^T J, r ~ N(0, I)
        for j in range(args.n_app_proj):
            r = torch.randn(face.shape, device=M.device, generator=g)
            gr, = torch.autograd.grad((face * r).sum(), ws, retain_graph=j < args.n_app_proj - 1)
            gw = gr.sum(1).double().cpu()                  # (b, 512)
            Mapp += gw.T @ gw / args.n_app_proj
        J_all.append(J.cpu())
        print(f'   jacobian {s + len(w)}/{n}')
    Mapp /= n
    J = torch.cat(J_all)                                   # cpu
    Jw = J.sum(2)                                          # shared-w Jacobian (n, 512, 512)
    Mid = torch.einsum('noi,noj->ij', Jw.double(), Jw.double()) / n     # identity metric in W
    per_layer = (J ** 2).sum((1, 3)).mean(0)               # identity sensitivity of each style layer
    ev, EV = torch.linalg.eigh(Mid)
    ev, EV = ev.flip(0).clamp_min(0), EV.flip(1)
    # whitened: identity change per unit of natural W variation
    covd = cov.double().cpu()
    lw, Uw = torch.linalg.eigh(covd)
    S_half = Uw @ torch.diag(lw.clamp_min(1e-12).sqrt()) @ Uw.T
    Mw = S_half @ Mid @ S_half
    evw, EVw = torch.linalg.eigh(Mw)
    evw, EVw = evw.flip(0).clamp_min(0), EVw.flip(1)
    dirs_id = (S_half @ EVw).T                             # W-space directions, rows, ordered by identity change per natural unit
    Ud, lamd = U.double().cpu(), lam.double().cpu()
    pc_id = torch.einsum('ik,ij,jk->k', Ud, Mid, Ud)       # identity sensitivity per unit length along PC k
    pc_id_nat = pc_id * lamd                               # ... per 1σ move along PC k
    # per-face consistency of the identity subspace (top-20) with the average
    k = 20
    top_mean = EV[:, :k]
    overl = []
    for i in range(n):
        Mi = Jw[i].double().T @ Jw[i].double()
        _, Vi = torch.linalg.eigh(Mi)
        Vi = Vi[:, -k:]
        overl.append(float((top_mean.T @ Vi).pow(2).sum() / k))
    # nuisance directions: change the image a lot but identity little.
    # Maximise  appearance - beta * identity  (each normalised by its average over W directions) over
    # unit-Mahalanobis directions in the top-100 PC subspace: eigenvectors of A_n - beta * I_n, largest first.
    B = Ud[:, :100] * lamd[:100].sqrt()                    # whitened coordinates of the top-100 PC subspace
    A_ = B.T @ Mapp @ B
    I_ = B.T @ Mid @ B
    es, Es = torch.linalg.eigh(A_ / torch.trace(A_) - args.nuis_beta * I_ / torch.trace(I_))
    es, Es = es.flip(0), Es.flip(1)                        # unit in whitened coords -> Mahalanobis length 1
    nuis = (B @ Es).T
    # appearance / identity per direction, relative to the average W direction
    def ratio(d):
        return float((d @ Mapp @ d) / (d @ Mid @ d))
    base_ratio = float(torch.trace(Mapp @ covd) / torch.trace(Mid @ covd))
    nuis_ratio = [ratio(nuis[i]) / base_ratio for i in range(10)]
    id_ratio = [ratio(dirs_id[i]) / base_ratio for i in range(10)]
    pr_id = float(evw.sum() ** 2 / (evw ** 2).sum())
    lw_a, _ = torch.linalg.eigh(Mapp @ covd)
    rep['C'] = {
        'n_faces': n,
        'identity_metric_eff_dim_whitened': pr_id,
        'identity_eig_whitened_first10': (evw[:10] / evw[0]).numpy().round(3).tolist(),
        'identity_dims_for_50_80_90pct': [int(np.searchsorted((evw.cumsum(0) / evw.sum()).numpy(), q) + 1) for q in (.5, .8, .9)],
        'per_layer_sensitivity_normalised': (per_layer / per_layer.sum()).numpy().round(4).tolist(),
        'identity_per_1sigma_pc1_10': (pc_id_nat[:10] / pc_id_nat.max()).numpy().round(3).tolist(),
        'pc_rank_most_identity_per_sigma_top10': torch.argsort(pc_id_nat, descending=True)[:10].add(1).tolist(),
        'identity_share_of_top10_top50_pcs': [float(pc_id_nat[:10].sum() / pc_id_nat.sum()), float(pc_id_nat[:50].sum() / pc_id_nat.sum())],
        'variance_share_of_top10_top50_pcs': [float(lamd[:10].sum() / lamd.sum()), float(lamd[:50].sum() / lamd.sum())],
        'per_face_top20_subspace_overlap_with_mean': [float(np.mean(overl)), float(np.min(overl))],
        'random_top20_overlap_expected': 20 / 512,
        'appearance_to_identity_ratio_rel_to_avg_nuisance_first10': np.round(nuis_ratio, 2).tolist(),
        'appearance_to_identity_ratio_rel_to_avg_identity_dirs_first10': np.round(id_ratio, 2).tolist(),
        'appearance_per_mahalanobis_unit_nuisance_vs_avg_first5':
            [round(float(nuis[i] @ Mapp @ nuis[i]) / float(torch.trace(Mapp @ covd) / 512), 2) for i in range(5)],
    }
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].semilogy(np.arange(1, 513), (evw / evw[0]).numpy()); ax[0].set_title('identity metric spectrum (whitened W)')
    ax[0].set_xlabel('eigen-direction')
    ax[1].bar(np.arange(M.num_ws), (per_layer / per_layer.sum()).numpy()); ax[1].set_xlabel('style layer (w input index)')
    ax[1].set_title('identity sensitivity per style layer')
    ax[2].semilogy(np.arange(1, 101), (pc_id_nat[:100] / pc_id_nat.max()).numpy(), 'o-', ms=3, label='identity change per 1σ')
    ax[2].semilogy(np.arange(1, 101), (lamd[:100] / lamd[0]).numpy(), label='W variance')
    ax[2].set_xlabel('PC'); ax[2].legend(); ax[2].set_title('PCs: variance vs identity change')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_C_identity.png'), dpi=110); plt.close(fig)
    return Mid.float(), dirs_id.float(), evw.float(), nuis.float(), es.float(), per_layer, Mapp.float()


# --------------------------------------------------------------------------- D
def part_d(M, args, out, rep, w0, mean, cov, prec, lam, U, dirs_id, nuis):
    print('D: which re-sampling makes useful (hard but realistic) samples')
    dev = M.device
    n = len(w0)
    base = M.broadcast(w0)
    sig = lam.sqrt()
    Lc = torch.linalg.cholesky(cov.double() + 1e-6 * torch.eye(512, dtype=torch.float64, device=cov.device)).float()
    g = torch.Generator(device=dev).manual_seed(2)

    def rn(*s):
        return torch.randn(*s, device=dev, generator=g)

    # adversarial direction: gradient of the student-teacher loss w.r.t. w (shared over layers)
    grads = []
    for s in range(0, n, 32):
        w = w0[s:s+32].clone().requires_grad_(True)
        _, face = M.render(M.broadcast(w))
        loss = ((M.s_emb(face) - M.t_emb(face)) ** 2).mean(1).sum()
        grads.append(torch.autograd.grad(loss, w)[0])
    gw = torch.cat(grads)
    gdir = F.normalize(gw, dim=1)
    # where does the adversarial gradient live?
    U_np = U
    g_pc = (gdir @ U_np) ** 2                                  # energy per PC
    di = F.normalize(dirs_id.to(dev), dim=1)
    g_id = (gdir @ di.T) ** 2
    rep['D_gradient'] = {
        'grad_energy_in_top10_50_pcs': [float(g_pc[:, :10].sum(1).mean()), float(g_pc[:, :50].sum(1).mean())],
        'grad_energy_in_top10_50_identity_dirs': [float(g_id[:, :10].sum(1).mean()), float(g_id[:, :50].sum(1).mean())],
        'uniform_baseline_10_50': [10 / 512, 50 / 512],
        'mean_pairwise_cos_between_faces': float(((gdir @ gdir.T).sum() - n) / (n * (n - 1))),
    }

    # candidate perturbation families, each scaled to the same Mahalanobis step length (natural units)
    def unit_maha(d):          # rescale rows to Mahalanobis length 1
        return d / mahalanobis(d, torch.zeros_like(mean), prec).unsqueeze(1)

    K = 50
    Q, _ = torch.linalg.qr(dirs_id[:20].T.to(dev))        # orthonormal basis of the identity subspace
    P_null = torch.eye(512, device=dev) - Q @ Q.T
    ALL = slice(None)
    fam = {   # name: (direction sampler, style layers it is applied to)
        'isotropic N(0,I) [original]': (lambda: rn(n, 512), ALL),
        'wcov N(0,Σ)': (lambda: rn(n, 512) @ Lc.T, ALL),
        'top-50 PCs (σ-scaled)': (lambda: (rn(n, K) * sig[:K]) @ U[:, :K].T, ALL),
        'identity-sensitive top-20': (lambda: rn(n, 20) @ dirs_id[:20].to(dev), ALL),
        'nuisance top-20': (lambda: rn(n, 20) @ nuis[:20].to(dev), ALL),
        'wcov minus identity top-20 subspace': (lambda: (rn(n, 512) @ Lc.T) @ P_null, ALL),
        'wcov, coarse layers 0-3 only': (lambda: rn(n, 512) @ Lc.T, GROUPS['coarse (0-3)']),
        'wcov, middle layers 4-7 only': (lambda: rn(n, 512) @ Lc.T, GROUPS['middle (4-7)']),
        'wcov, fine layers 8-13 only': (lambda: rn(n, 512) @ Lc.T, GROUPS['fine (8-13)']),
        'adversarial (loss gradient)': (lambda: gw.clone(), ALL),
    }
    steps = args.maha_steps
    table = {}
    for name, (f, layers) in fam.items():
        table[name] = []
        for st in steps:
            d = unit_maha(f()) * st
            ws2 = base.clone()
            ws2[:, layers] += d.unsqueeze(1)
            m = summary(M.measure(base, ws2))
            w2 = w0 + d
            m['maha'] = float(mahalanobis(w2, mean, prec).median())
            m['eucl'] = float(d.norm(dim=1).mean())
            m['step'] = st
            table[name].append(m)
    m0 = summary(M.measure(base, base))
    rep['D'] = {'reference_no_move': m0, 'families': table,
                'note': 'step = Mahalanobis length of the move; id_cos = teacher cos(original, moved); '
                        'mse/st_cos = student (official TinyFaR-A) vs teacher on the moved face; '
                        'D = StyleGAN discriminator score (higher = more realistic)'}
    # what the original rule actually does: coef ~ (cos+1)/2 of a trained student ~ 0.9 -> |d| ~ 0.9*22.6
    iso = 0.9 * rn(n, 512)
    rep['D']['original_rule_typical_step_maha'] = float(mahalanobis(iso, torch.zeros_like(mean), prec).median())
    rep['D']['original_rule_typical'] = summary(M.measure(base, base + iso.unsqueeze(1)))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for name, rows in table.items():
        ax[0].plot([r['step'] for r in rows], [r['mse'] for r in rows], 'o-', label=name)
        ax[1].plot([1 - r['id_cos'] for r in rows], [r['mse'] for r in rows], 'o-', label=name)
        ax[2].plot([r['step'] for r in rows], [r['D'] for r in rows], 'o-', label=name)
    ax[0].axhline(m0['mse'], color='k', ls=':', label='no move'); ax[2].axhline(m0['D'], color='k', ls=':')
    ax[0].set_xlabel('Mahalanobis step'); ax[0].set_ylabel('student-teacher MSE'); ax[0].set_title('hardness for the student')
    ax[1].set_xlabel('identity change (1 - teacher cos)'); ax[1].set_ylabel('student-teacher MSE')
    ax[1].set_title('hardness vs identity change')
    ax[2].set_xlabel('Mahalanobis step'); ax[2].set_ylabel('D score'); ax[2].set_title('realism (StyleGAN D)')
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_D_learning.png'), dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- E
@torch.no_grad()
def part_e(M, out, w0, lam, U, dirs_id, nuis):
    print('E: grids')
    dev = M.device
    sig = lam.sqrt()
    alphas = [-3, -2, -1, 0, 1, 2, 3]

    def grid(rows, fname, labels):
        imgs = []
        for ws_row in rows:
            _, face = M.render(ws_row)
            imgs.append(face.cpu())
        A = torch.stack(imgs)                         # rows, cols, 3, 112, 112
        r, c = A.shape[:2]
        fig, ax = plt.subplots(r, c, figsize=(c * 1.3, r * 1.4))
        for i in range(r):
            for j in range(c):
                ax[i, j].imshow(A[i, j].permute(1, 2, 0).numpy()); ax[i, j].axis('off')
            ax[i, 0].set_title(labels[i], fontsize=6, loc='left')
        fig.tight_layout(pad=0.1); fig.savefig(os.path.join(out, fname), dpi=100); plt.close(fig)

    w = w0[0]
    def row(d, layers=slice(None)):
        ws = M.broadcast(w.repeat(len(alphas), 1))
        for i, a in enumerate(alphas):
            ws[i, layers] += a * d
        return ws
    grid([row(sig[k] * U[:, k]) for k in range(10)], 'grid_pca.png', [f'PC{k+1} (-3σ..+3σ)' for k in range(10)])
    grid([row(0.5 * dirs_id[k].to(dev)) for k in range(5)] + [row(nuis[k].to(dev)) for k in range(5)],
         'grid_identity_vs_nuisance.png',
         [f'identity-sensitive #{k+1} (Mahalanobis -1.5..+1.5)' for k in range(5)] +
         [f'nuisance #{k+1} (Mahalanobis -3..+3)' for k in range(5)])
    rows, labels = [], []
    for k in range(3):
        for gname, sl in GROUPS.items():
            rows.append(row(sig[k] * U[:, k], sl)); labels.append(f'PC{k+1} -3σ..+3σ, {gname} only')
    grid(rows, 'grid_layer_groups.png', labels)
    g = torch.Generator(device=dev).manual_seed(3)
    rows, labels = [], []
    for f in range(4):
        ws = M.broadcast(w0[f].repeat(len(alphas), 1))
        for i, c in enumerate([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]):
            ws[i] += c * torch.randn(512, device=dev, generator=g)
        rows.append(ws); labels.append(f'face {f}: + c*N(0,I), c = 0,.1,.25,.5,.75,.9,1')
    grid(rows, 'grid_isotropic_resampling.png', labels)


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'latent_analysis'))
    p.add_argument('--student', default=os.path.join(SCRIPT_DIR, 'checkpoints', 'SynthDistill-TinyFaR-A.pt'),
                   help='trained student used to measure sample hardness (official TinyFaR-A)')
    p.add_argument('--teacher_checkpoint', default=None)
    p.add_argument('--stylegan_repo', default=os.path.join(SCRIPT_DIR, 'stylegan3'))
    p.add_argument('--stylegan_pkl', default=os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'))
    p.add_argument('--stylegan_ref_ops', action='store_true')
    p.add_argument('--n_stats', type=int, default=100_000)
    p.add_argument('--n_faces', type=int, default=64, help='faces for sweeps and part D')
    p.add_argument('--n_pcs', type=int, default=40)
    p.add_argument('--n_layer_pcs', type=int, default=10)
    p.add_argument('--L', type=float, default=5.0, help='fixed Euclidean step for sweeps')
    p.add_argument('--n_jac', type=int, default=32)
    p.add_argument('--jac_bs', type=int, default=8)
    p.add_argument('--nuis_beta', type=float, default=3.0, help='identity penalty for nuisance directions (larger = more identity-preserving, less visible change)')
    p.add_argument('--n_app_proj', type=int, default=256, help='random projections for the appearance metric')
    p.add_argument('--maha_steps', type=float, nargs='+', default=[2, 4, 8, 16, 32])
    p.add_argument('--parts', default='ABCDE')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    dev = torch.device('cuda')
    t0 = time.time()
    M = Models(args, dev)
    rep = {'args': vars(args)}
    mean, cov, lam, U, prec = part_a(M, args, args.out, rep)
    g = torch.Generator(device=dev).manual_seed(123)
    with torch.no_grad():
        w0 = M.G.mapping(torch.randn(args.n_faces, M.G.z_dim, device=dev, generator=g), None, truncation_psi=1.0)[:, 0]
    if 'B' in args.parts:
        part_b(M, args, args.out, rep, w0, lam, U)
    Mid, dirs_id, evw, nuis, es, per_layer, Mapp = part_c(M, args, args.out, rep, w0, cov, lam, U)
    np.savez(os.path.join(args.out, 'directions.npz'), mean=mean.cpu().numpy(), cov=cov.cpu().numpy(),
             pca_U=U.cpu().numpy(), pca_var=lam.cpu().numpy(), identity_metric=Mid.numpy(),
             appearance_metric=Mapp.numpy(),
             identity_dirs=dirs_id.numpy(), identity_eig=evw.numpy(), nuisance_dirs=nuis.numpy(),
             nuisance_eig=es.numpy(), per_layer_identity=per_layer.numpy())
    if 'D' in args.parts:
        part_d(M, args, args.out, rep, w0, mean, cov, prec, lam, U, dirs_id.to(dev), nuis.to(dev))
    if 'E' in args.parts:
        part_e(M, args.out, w0, lam, U, dirs_id.to(dev), nuis.to(dev))
    rep['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    print(f'done in {rep["seconds"]} s -> {args.out}')


if __name__ == '__main__':
    main()
