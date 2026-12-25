'''
Adaptive from-scratch SynthDistill training (a modified copy of train.py; train.py itself is unchanged).

With every extension switched off (--cats general, no augmentation, --aux_attr 0) this is the original algorithm:
TinyFaR-A from its ImageNet initialisation, StyleGAN2-FFHQ faces generated online, per-image MSE to the frozen ArcFace
IResNet-100 embedding, two steps per iteration (fresh faces, then faces re-sampled around them with noise scaled by
the student-teacher cosine), Adam, StepLR(gamma 0.5). Only the budget is a CLI choice (--epochs x --iters).

Extensions (all opt-in):
  categories (--cats)   each sample of step 1 is drawn from one category with probability p_c:
      general : the original fresh StyleGAN face
      sg_pose : StyleGAN w moved along the yaw direction (results/attr_dirs.npz, checked by verify_directions.py),
                away from frontal, by U(--pose_mag) attribute standard deviations
      sg_age  : StyleGAN w edited by the age mapper (--age_mapper, default am2) toward a random target age bin
                (young 10-25 / middle 32-50 / old 65-85; the source age is read from the linear age predictor of w)
      eg3d    : an SDXL-refined EG3D face (camera yaw up to 70 deg) from cached pools (--eg3d_pool)
      adv     : a StyleGAN face from the adversarial latent generator (adv_generator.py), trained online against
                the current student to find faces where student and teacher disagree (semi-hard), under realism /
                W-prior / teacher-quality / diversity constraints; one adversary step every --adv_every iterations
    step 2 re-samples around every StyleGAN sample of step 1 as in the original (edited ones keep their edit);
    EG3D rows of step 2 are fresh EG3D faces.
  warm-up (--warmup E)  the first E epochs use general only and no augmentation (identical to the original)
  adaptation (--adapt)  after every epoch the student is evaluated on LFW, CP-LFW, CFP-FP, CA-LFW, AgeDB-30;
      the next epoch's p_c follow the gaps to the teacher on split A only (split B / full are reported):
        p_general = max(--general_min, share of the LFW gap);  the rest is split between pose and age by their
        gaps (pose further split sg_pose : eg3d by --eg3d_share), each category at least --floor; no p_c moves by
        more than --max_step per epoch; after warm-up the edited share ramps in over --ramp epochs
  augmentation          probabilistic, on the final image, before both teacher and student (the teacher always sees
      exactly what the student sees): --aug_gray, --aug_lowres (down to 20-56 px and back), --aug_blur, --aug_jitter
  auxiliary heads (--aux_attr W)  a small head on the student's backbone features predicts (yaw, age) of each face;
      targets: StyleGAN -> the linear yaw / age predictors of its w; EG3D -> camera yaw (age masked)

--l_rel w (opt-in): relational KD, adds w x MSE between the student and teacher in-batch cosine-similarity matrices.
category sg_id with --c2_pkl snap.pkl (opt-in, c2/): groups of --id_k faces of one person from the yaw / age-conditional
      generator; --l_relg w adds w x MSE between student and teacher cosines over the same-person pairs only.
Per epoch: checkpoint (resumable), benchmark accuracies, category weights and per-category training loss in
<out>/epochs.json.
    python train_adaptive.py --name scratch_control
    python train_adaptive.py --name scratch_adaptive --cats general,sg_pose,sg_age,eg3d --warmup 3 --adapt \
        --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1
'''
import os, sys, json, time, random
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import argparse
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--name', required=True)
p.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'scratch'))
p.add_argument('--epochs', type=int, default=16)
p.add_argument('--iters', type=int, default=2000, help='iterations per epoch (each = 2 steps of --batch faces)')
p.add_argument('--batch', type=int, default=128)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--lr_step', type=int, default=8, help='StepLR step in epochs (original: 10 of 21)')
p.add_argument('--seed', type=int, default=2021)
p.add_argument('--resampling_coef', type=float, default=1.0)
p.add_argument('--cats', default='general')
p.add_argument('--init_p', default='', help='p_c used after warm-up until the first adaptation, e.g. general=.5,sg_pose=.15,...')
p.add_argument('--warmup', type=int, default=0)
p.add_argument('--adapt', action='store_true')
p.add_argument('--general_min', type=float, default=0.6, help='plain faces never below this share (literature: keep >=60%%)')
p.add_argument('--floor', type=float, default=0.05)
p.add_argument('--ramp', type=int, default=3, help='epochs after warm-up over which the non-general share ramps up linearly')
p.add_argument('--max_step', type=float, default=0.05, help='max change of any p_c per adaptation')
p.add_argument('--eg3d_share', type=float, default=0.5, help='share of the pose weight that goes to EG3D')
p.add_argument('--pose_mag', type=float, nargs=2, default=[0.5, 2.0])
p.add_argument('--age_mapper', default='am2')
p.add_argument('--balanced_mapper', default='', help='opt-in: name of a balanced_mapper.py run; sg_pose / sg_age faces are then '
               'drawn from it (sg_pose: |yaw| ~ U(--bal_yaw), own age; sg_age: age bins, own yaw) instead of the linear yaw '
               'walk / the age mapper')
p.add_argument('--bal_yaw', type=float, nargs=2, default=[25., 50.], help='sg_pose target |yaw| range (deg) with --balanced_mapper')
p.add_argument('--bal_rel_age', type=float, default=0, help='>0 with --balanced_mapper: sg_age targets clipped to the source '
               'age +-R and to --bal_age_range (match the mapper\'s training range, e.g. 35 for bm2 / bm3)')
p.add_argument('--bal_age_range', type=float, nargs=2, default=[12., 80.])
p.add_argument('--eg3d_pool', default='data/eg3d_64k_ref,data/eg3d_64k_b_ref,data/eg3dmv_64k_ref')
p.add_argument('--aug_gray', type=float, default=0.0)
p.add_argument('--aug_lowres', type=float, default=0.0)
p.add_argument('--aug_blur', type=float, default=0.0)
p.add_argument('--aug_jitter', type=float, default=0.0)
p.add_argument('--aux_attr', type=float, default=0.0)
p.add_argument('--l_rel', type=float, default=0.0, help='opt-in relational KD: weight of the MSE between the student and '
               'teacher in-batch cosine-similarity matrices (off-diagonal), added to the original embedding MSE')
p.add_argument('--teacher_checkpoint', default=os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth'))
p.add_argument('--resume', action='store_true')
p.add_argument('--branch_from', default='', help='start from <dir>/ckpt_ep<E>.pt of another run (shared warm-up)')
p.add_argument('--branch_epoch', type=int, default=-1)
p.add_argument('--log_every', type=int, default=250)
g = p.add_argument_group('same-person groups from the C2 generator (category sg_id)')
g.add_argument('--c2_pkl', default='', help='snapshot of c2/train_c2.py')
g.add_argument('--id_k', type=int, default=4, help='faces per person'); g.add_argument('--id_yaw', type=float, default=50., help='yaw ~ U(-x, x) deg')
g.add_argument('--id_age', type=float, nargs=2, default=[10., 75.]); g.add_argument('--id_dage', type=float, default=30., help='max age offset within a group')
g.add_argument('--l_relg', type=float, default=0.0)
g = p.add_argument_group('adversarial generator (category adv)')
g.add_argument('--adv_bs', type=int, default=16); g.add_argument('--adv_every', type=int, default=1)
g.add_argument('--adv_lr', type=float, default=1e-4); g.add_argument('--adv_pretrain', type=int, default=500,
               help='adversary steps before the first epoch that uses adv')
g.add_argument('--adv_k', type=float, default=2.0, help='semi-hard target: disagreement d -> k x the source face\'s d')
g.add_argument('--adv_dmax', type=float, default=0.6)
g.add_argument('--adv_real_q', type=float, default=0.25); g.add_argument('--adv_l_real', type=float, default=3.0)
g.add_argument('--adv_layers', type=int, default=8, help='adversary edits W+ layers 0..n-1 only (8: coarse + middle)')
g.add_argument('--adv_l_wprior', type=float, default=1.0); g.add_argument('--adv_l_tq', type=float, default=1.0)
g.add_argument('--adv_l_uni', type=float, default=1.0); g.add_argument('--adv_l_reg', type=float, default=0.05)
g.add_argument('--adv_l_color', type=float, default=1.0)
g.add_argument('--adv_l_id', type=float, default=5.0); g.add_argument('--adv_id_m', type=float, default=0.3)
g.add_argument('--adv_l_ms', type=float, default=5.0); g.add_argument('--adv_ms_m', type=float, default=0.3,
               help='mode seeking: two z of one source must differ by >= m in teacher cosine distance')
a = p.parse_args()
CATS = a.cats.split(',')
ALL = ['general', 'sg_pose', 'sg_age', 'eg3d', 'adv', 'sg_id']
assert all(c in ALL for c in CATS) and 'general' in CATS, CATS
assert ('sg_id' in CATS) == bool(a.c2_pkl) and not ('sg_id' in CATS and a.adapt), 'sg_id needs --c2_pkl and a fixed mixture'
assert a.l_relg == 0 or 'sg_id' in CATS, '--l_relg needs the sg_id category'
OUT = os.path.join(a.out, a.name); os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda')
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.backends.cudnn.benchmark = False   # as the original; the per-batch StyleGAN count varies (benchmark mode re-tunes every shape)

# ---------------- models ----------------
from src.Network import LightNetwork
from src.ArcFace import get_FaceRecognition_transformer
from src.stylegan_utils import load_stylegan, synthesize
student = LightNetwork(model_name='tinynet_a').to(dev)                       # ImageNet init, as the original
teacher = get_FaceRecognition_transformer(dev, checkpoint_path=a.teacher_checkpoint)
G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), dev)
NW = G.num_ws
aux = torch.nn.Linear(student.cnn.num_features, 2).to(dev) if a.aux_attr > 0 else None
params = list(student.parameters()) + (list(aux.parameters()) if aux is not None else [])
opt = torch.optim.Adam(params, lr=a.lr)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_step, gamma=0.5)

AD = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
tt = lambda k: torch.as_tensor(AD[k], dtype=torch.float32, device=dev)
yaw_dir, yaw_beta, yaw_b = tt('yaw_dir'), tt('yaw_beta'), float(AD['yaw_b'])
age_beta, age_b = tt('age_beta'), float(AD['age_b'])
YAW_STEP = float(AD['yaw_std']) / float(AD['yaw_gain'])
YAW_STD, AGE_MEAN, AGE_STD = float(AD['yaw_std']), 38.6, float(AD['age_std'])
mapper = bmapper = None
if a.balanced_mapper:
    import balanced_mapper as BMod
    bmapper = BMod.load_mapper(dev, a.balanced_mapper)
elif 'sg_age' in CATS:
    from age_mapper import load_mapper
    mapper = load_mapper(dev, a.age_mapper)
adv = None
if 'adv' in CATS:
    from adv_generator import Adversary
    adv = Adversary(dev, G, teacher, a)
    print(f'adversary: realism floor tau {adv.tau:.3f}', flush=True)
G2 = None
if a.c2_pkl:
    from c2.cond import load_c2, encode_c
    G2 = load_c2(a.c2_pkl, dev)
AGE_BINS = torch.tensor([[10., 25.], [32., 50.], [65., 85.]], device=dev)

pool_img = pool_yaw = None
if 'eg3d' in CATS:
    imgs, yaws = [], []
    for d in a.eg3d_pool.split(','):
        imgs.append(np.load(os.path.join(SCRIPT_DIR, d, 'images.npy')))       # fully in RAM (2.4 GB each)
        src = json.load(open(os.path.join(SCRIPT_DIR, d, 'meta.json'))).get('refined_from') or d.replace('_ref', '')
        pp = os.path.join(src if os.path.isabs(src) else os.path.join(SCRIPT_DIR, src), 'pose.npy')
        yaws.append(np.load(pp)[:len(imgs[-1]), 0] if os.path.exists(pp) else np.full(len(imgs[-1]), np.nan, np.float32))
    pool_img = torch.from_numpy(np.concatenate(imgs)); pool_yaw = torch.from_numpy(np.concatenate(yaws).astype(np.float32))
    print(f'EG3D pool: {len(pool_img)} faces, camera yaw known for {np.isfinite(pool_yaw.numpy()).mean()*100:.0f}%', flush=True)

# ---------------- benchmarks ----------------
from eval import load_bin
from finetune_rounds import evaluate, TARGETS
bench = {t: load_bin(os.path.join(SCRIPT_DIR, 'binaries', t + '.bin')) for t in TARGETS}
T_ACC = json.load(open(os.path.join(SCRIPT_DIR, 'results', 'finetune', 'teacher_eval.json')))
GAPCATS = {'general': ['lfw'], 'pose': ['cplfw', 'cfp_fp'], 'age': ['calfw', 'agedb_30']}


def weights_from(acc):
    gap = {c: max(0., float(np.mean([T_ACC[t]['A'] - acc[t]['A'] for t in ts]))) for c, ts in GAPCATS.items()}
    s = sum(gap.values()) or 1.
    pg = max(a.general_min, gap['general'] / s)
    rest = 1. - pg
    pa = gap['age'] / max(gap['pose'] + gap['age'], 1e-9)
    w = {'general': pg}
    pose_c = [c for c in ('sg_pose', 'eg3d') if c in CATS]
    if 'sg_age' in CATS:
        w['sg_age'] = rest * (pa if pose_c else 1.)
    for c in pose_c:
        share = (a.eg3d_share if c == 'eg3d' else 1 - a.eg3d_share) if len(pose_c) == 2 else 1.
        w[c] = rest * (1 - pa if 'sg_age' in CATS else 1.) * share
    for c in CATS:
        w[c] = max(w.get(c, 0.), a.floor if c != 'general' else 0.)
    s = sum(w.values())
    return {c: w[c] / s for c in CATS}, gap


# ---------------- sampling ----------------
LUMA = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def fresh_w(n):
    return G.mapping(torch.randn(n, G.z_dim, device=dev), None, truncation_psi=1.0)[:, 0]


@torch.no_grad()
def make_step1(n, probs):
    '''-> dict(cat (n,), ws (n_sg, NW, 512) for StyleGAN rows, eg3d_idx, sg_rows, eg_rows)'''
    names = list(probs); pv = torch.tensor([probs[c] for c in names])
    cat = torch.multinomial(pv, n, replacement=True)
    cat_names = [names[i] for i in cat.tolist()]
    sg = torch.tensor([c != 'eg3d' for c in cat_names]); eg = ~sg
    w = fresh_w(int(sg.sum()))
    ws = w[:, None].repeat(1, NW, 1)
    csg = [c for c in cat_names if c != 'eg3d']
    m_pose = torch.tensor([c == 'sg_pose' for c in csg], device=dev)
    m_age = torch.tensor([c == 'sg_age' for c in csg], device=dev)
    if bmapper is not None:                     # balanced mapper: one conditional generator edit for pose and age
        if m_pose.any():
            wp = w[m_pose]; yaw0, age0 = bmapper.predict(wp)
            sign = torch.where(yaw0.abs() > 5, torch.sign(yaw0), torch.randint(0, 2, yaw0.shape, device=dev).float() * 2 - 1)
            mag = a.bal_yaw[0] + (a.bal_yaw[1] - a.bal_yaw[0]) * torch.rand(len(wp), device=dev)
            ws[m_pose] = bmapper(wp, sign * mag, age0)[0]
        if m_age.any():
            wa = w[m_age]; yaw0, age0 = bmapper.predict(wa)
            b = AGE_BINS[torch.randint(0, 3, (len(wa),), device=dev)]
            tgt = b[:, 0] + (b[:, 1] - b[:, 0]) * torch.rand(len(wa), device=dev)
            if a.bal_rel_age > 0:               # stay in the range the mapper was trained on (balanced_mapper --rel_age)
                tgt = torch.minimum(torch.maximum(tgt, age0 - a.bal_rel_age), age0 + a.bal_rel_age).clamp(*a.bal_age_range)
            ws[m_age] = bmapper(wa, yaw0, tgt)[0]
        m_pose = m_age = torch.zeros_like(m_pose)
    if m_pose.any():
        wp = w[m_pose]; yp = wp @ yaw_beta + yaw_b
        sign = torch.where(yp.abs() > 0.05, torch.sign(yp), torch.randint(0, 2, yp.shape, device=dev).float() * 2 - 1)
        mag = a.pose_mag[0] + (a.pose_mag[1] - a.pose_mag[0]) * torch.rand(len(wp), device=dev)
        ws[m_pose] = (wp + (sign * mag * YAW_STEP)[:, None] * yaw_dir)[:, None].repeat(1, NW, 1)
    if m_age.any():
        wa = w[m_age]; age0 = wa @ age_beta + age_b
        b = AGE_BINS[torch.randint(0, 3, (len(wa),), device=dev)]
        tgt = b[:, 0] + (b[:, 1] - b[:, 0]) * torch.rand(len(wa), device=dev)
        ws[m_age] = mapper(wa, (tgt - age0).clamp(-35, 55))[0]
    m_adv = torch.tensor([c == 'adv' for c in csg], device=dev)
    if m_adv.any():
        ws[m_adv] = adv.sample(w[m_adv])
    ident = {}
    if G2 is not None:                          # groups of id_k faces of one person at different yaw / age
        m_id = torch.tensor([c == 'sg_id' for c in csg], dtype=torch.bool, device=dev); k = int(m_id.sum())
        g_id = torch.arange(k, device=dev) // a.id_k; np_ = k // a.id_k + 1
        if k:
            z = torch.randn(np_, G2.z_dim, device=dev)[g_id]
            age = (a.id_age[0] + (a.id_age[1] - a.id_age[0]) * torch.rand(np_, device=dev))[g_id] + a.id_dage * (2 * torch.rand(k, device=dev) - 1)
            ws[m_id] = G2.mapping(z, encode_c(a.id_yaw * (2 * torch.rand(k, device=dev) - 1), age.clamp(5, 85)))
        gid = torch.full((n,), -1, device=dev); gid[torch.tensor([c == 'sg_id' for c in cat_names], device=dev)] = g_id
        ident = dict(m_id=m_id, gid=gid)
    eg_idx = torch.randint(0, len(pool_img), (int(eg.sum()),)) if eg.any() else torch.zeros(0, dtype=torch.long)
    return dict(cat=cat, names=names, ws=ws, sg=sg, eg=eg, eg_idx=eg_idx, **ident)


@torch.no_grad()
def render(s):
    n = len(s['cat']); x = torch.empty(n, 3, 112, 112, device=dev)
    if s['sg'].any():
        if G2 is None or not s['m_id'].any():
            x[s['sg'].to(dev)] = synthesize(G.synthesis, s['ws'])
        else:
            y, m = torch.empty(len(s['ws']), 3, 112, 112, device=dev), s['m_id']
            if (~m).any(): y[~m] = synthesize(G.synthesis, s['ws'][~m])
            y[m] = synthesize(G2.synthesis, s['ws'][m]); x[s['sg'].to(dev)] = y
    if s['eg'].any():
        x[s['eg'].to(dev)] = pool_img[s['eg_idx']].to(dev, non_blocking=True).float() / 255.
    return x


@torch.no_grad()
def resample(s, emb_s, emb_t):
    '''original step 2 for StyleGAN rows (noise scaled by (cos+1)/2), fresh EG3D faces for EG3D rows'''
    s2 = dict(s); sgd = s['sg'].to(dev)
    if s['sg'].any():
        coef = ((F.cosine_similarity(emb_s[sgd], emb_t[sgd]) + 1) / 2.)
        noise = torch.randn(int(s['sg'].sum()), s['ws'].shape[-1], device=dev)
        if G2 is not None and s['m_id'].any():                  # one shared step per person, so a group stays one person
            m = s['m_id']; g = s['gid'][s['gid'] >= 0]; k = int(g.max()) + 1
            coef[m] = (torch.zeros(k, device=dev, dtype=coef.dtype).index_add_(0, g, coef[m]) / torch.bincount(g, minlength=k))[g]
            noise[m] = torch.randn(k, noise.shape[1], device=dev)[g]
        s2['ws'] = s['ws'] + (coef[:, None] * a.resampling_coef * noise)[:, None]
    if s['eg'].any():
        s2['eg_idx'] = torch.randint(0, len(pool_img), (int(s['eg'].sum()),))
    return s2


@torch.no_grad()
def augment(x, on):
    if not on:
        return x
    n = len(x)
    if a.aug_lowres > 0:
        m = torch.rand(n, device=dev) < a.aug_lowres
        if m.any():
            r = int(np.random.randint(20, 57))
            x[m] = F.interpolate(F.interpolate(x[m], size=r, mode='bilinear', antialias=True, align_corners=False),
                                 size=112, mode='bilinear', align_corners=False)
    if a.aug_blur > 0:
        m = torch.rand(n, device=dev) < a.aug_blur
        if m.any():
            sig = float(np.random.uniform(0.5, 1.8)); k = int(4 * sig) | 1
            t = torch.arange(k, device=dev, dtype=torch.float32) - k // 2
            g = torch.exp(-t ** 2 / (2 * sig ** 2)); g = g / g.sum()
            y = F.pad(x[m], (k // 2,) * 4, mode='reflect')
            y = F.conv2d(y, g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
            x[m] = F.conv2d(y, g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
    if a.aug_jitter > 0:
        m = torch.rand(n, device=dev) < a.aug_jitter
        if m.any():
            k = int(m.sum())
            br = 1 + 0.3 * (torch.rand(k, 1, 1, 1, device=dev) - .5); ct = 1 + 0.3 * (torch.rand(k, 1, 1, 1, device=dev) - .5)
            mu = x[m].mean((1, 2, 3), keepdim=True)
            x[m] = ((x[m] - mu) * ct + mu) * br
    if a.aug_gray > 0:
        m = torch.rand(n, device=dev) < a.aug_gray
        x = torch.where(m.view(-1, 1, 1, 1), (x * LUMA).sum(1, keepdim=True).expand_as(x), x)
    return x.clamp(0, 1)


def attr_targets(s):
    '''(yaw, age) normalised targets and mask for the auxiliary head'''
    n = len(s['cat']); y = torch.zeros(n, 2, device=dev); m = torch.zeros(n, 2, device=dev)
    sgd = s['sg'].to(dev)
    if s['sg'].any():
        wm = s['ws'].mean(1)
        y[sgd, 0] = (wm @ yaw_beta + yaw_b) / YAW_STD; y[sgd, 1] = (wm @ age_beta + age_b - AGE_MEAN) / AGE_STD; m[sgd] = 1
    if s['eg'].any():
        yy = pool_yaw[s['eg_idx']].to(dev)
        ok = torch.isfinite(yy)
        egd = torch.nonzero(s['eg'].to(dev)).squeeze(1)
        # camera yaw (rad) -> MediaPipe-ratio units: ratio ~ deg / CAL (results/verify_dirs/report.json)
        y[egd[ok], 0] = torch.rad2deg(yy[ok]) / CAL / YAW_STD; m[egd[ok], 0] = 1
    return y, m


CAL = 90.
_rep = os.path.join(SCRIPT_DIR, 'results', 'verify_dirs', 'report.json')
if os.path.exists(_rep):
    CAL = abs(json.load(open(_rep))['calib_deg_per_ratio'])


def train_step(x, s, aug_on, stats):
    x = augment(x, aug_on)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        emb_t = teacher.transform(x * 255.).float()
    feat = student.cnn((x - 0.5) / 0.5)
    emb_s = student.fc(feat)
    per = ((emb_s - emb_t) ** 2).mean(1)
    loss = per.mean()
    if aux is not None:
        yt, mk = attr_targets(s)
        la = (((aux(feat) - yt) ** 2) * mk).sum() / mk.sum().clamp(min=1)
        loss = loss + a.aux_attr * la
        stats['aux'] = stats.get('aux', 0.) + la.item()
    if a.l_rel > 0:                                             # relational KD: match the in-batch similarity structure
        zs, zt = F.normalize(emb_s.float(), dim=1), F.normalize(emb_t, dim=1)
        off = ~torch.eye(len(zs), dtype=torch.bool, device=dev)
        lr_ = ((zs @ zs.T - zt @ zt.T) ** 2)[off].mean()
        loss = loss + a.l_rel * lr_
        stats['rel'] = stats.get('rel', 0.) + lr_.item()
    if a.l_relg > 0:                                            # relational KD on the same-person pairs only
        g = s['gid']; same = (g[:, None] == g[None]) & (g[:, None] >= 0); same.fill_diagonal_(False)
        if same.any():
            zs, zt = F.normalize(emb_s.float(), dim=1), F.normalize(emb_t, dim=1)
            lg = ((zs @ zs.T - zt @ zt.T) ** 2)[same].mean(); loss = loss + a.l_relg * lg
            stats['relg'] = stats.get('relg', 0.) + lg.item()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        for ci, c in enumerate(s['names']):
            mm = s['cat'].to(dev) == ci
            if mm.any():
                stats.setdefault(c, [0., 0])
                stats[c][0] += per[mm].sum().item(); stats[c][1] += int(mm.sum())
    return emb_s.detach(), emb_t


def student_eval():
    student.eval()
    acc = evaluate(lambda x: student((x - 0.5) / 0.5), bench, dev)
    student.train()
    return acc


def summary(acc):
    T = {t: T_ACC[t]['full'] for t in TARGETS}
    f = {t: acc[t]['full'] for t in TARGETS}
    return dict(pose_gap=round(((T['cplfw'] - f['cplfw']) + (T['cfp_fp'] - f['cfp_fp'])) / 2, 2),
                age_gap=round(((T['calfw'] - f['calfw']) + (T['agedb_30'] - f['agedb_30'])) / 2, 2),
                mean_full=round(float(np.mean(list(f.values()))), 2),
                mean_B=round(float(np.mean([acc[t]['B'] for t in TARGETS])), 2), **{t: round(v, 2) for t, v in f.items()})


# ---------------- run ----------------
log_path = os.path.join(OUT, 'epochs.json'); ck = os.path.join(OUT, 'checkpoint_last.pt')
hist, start = [], 0
probs = {'general': 1.0}
if a.resume and os.path.exists(ck):
    c = torch.load(ck, map_location='cpu')
    student.load_state_dict(c['student']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    if aux is not None: aux.load_state_dict(c['aux'])
    if adv is not None and c.get('adv'): adv.load(c['adv'])
    start, probs, hist = c['epoch'] + 1, c['probs'], json.load(open(log_path))
    torch.manual_seed(a.seed + start); np.random.seed(a.seed + start)
    print(f'resumed at epoch {start}', flush=True)
elif a.branch_from:
    c = torch.load(os.path.join(a.branch_from, f'ckpt_ep{a.branch_epoch}.pt'), map_location='cpu')
    student.load_state_dict(c['student']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    hist = [dict(h, branched_from=a.branch_from) for h in json.load(open(os.path.join(a.branch_from, 'epochs.json')))[:a.branch_epoch + 1]]
    start = a.branch_epoch + 1
    if a.adapt and CATS != ['general']:
        probs, gap = weights_from(hist[-1]['acc']); hist[-1] = dict(hist[-1], next_probs=probs, gaps_A=gap)
    torch.manual_seed(a.seed + start); np.random.seed(a.seed + start)
    json.dump(vars(a), open(os.path.join(OUT, 'args.json'), 'w'), indent=1)
    print(f'branched from {a.branch_from} epoch {a.branch_epoch}; next p {probs}', flush=True)
else:
    json.dump(vars(a), open(os.path.join(OUT, 'args.json'), 'w'), indent=1)
init_p = {k: float(v) for k, v in (x.split('=') for x in a.init_p.split(',') if x)}

student.train()
for ep in range(start, a.epochs):
    warm = ep < a.warmup
    if warm or CATS == ['general']:
        probs = {'general': 1.0}
    elif init_p and not a.adapt:                                # fixed mixture (also after --branch_from)
        probs = {c: init_p.get(c, 0.) / sum(init_p.get(k, 0.) for k in CATS) for c in CATS}
    elif ep == a.warmup and init_p:
        probs = {c: init_p.get(c, 0.) / sum(init_p.get(k, 0.) for k in CATS) for c in CATS}
    elif ep == a.warmup and not (a.adapt and hist):
        probs = {c: 1. / len(CATS) for c in CATS}
    # (otherwise probs were set by the adaptation after the previous epoch)
    aug_on = not warm
    run_p = probs
    if not warm and a.ramp > 0 and CATS != ['general']:      # ramp the edited share in: r = 1/ramp ... 1
        r = min(1., (ep - a.warmup + 1) / a.ramp)
        run_p = {c: (v * r if c != 'general' else 0.) for c, v in probs.items()}
        run_p['general'] = 1. - sum(v for c, v in run_p.items() if c != 'general')
    print(f'=== epoch {ep}  lr {opt.param_groups[0]["lr"]:.2e}  p {({k: round(v, 3) for k, v in run_p.items()})}  aug {aug_on}', flush=True)
    stats = {}; t0 = time.time()
    adv_on = adv is not None and run_p.get('adv', 0) > 0
    if adv_on and not getattr(adv, 'pretrained', False):
        if not (a.resume and os.path.exists(ck)):
            for k in range(a.adv_pretrain):
                adv.step(student)
                if (k + 1) % 100 == 0: print(f'  adversary pretrain {k + 1}/{a.adv_pretrain}  {adv.pop_log()}', flush=True)
        adv.pretrained = True
    for it in range(a.iters):
        if adv_on and it % a.adv_every == 0:
            adv.step(student)
        s = make_step1(a.batch, run_p)
        x = render(s)
        es, et = train_step(x, s, aug_on, stats)
        s2 = resample(s, es, et)
        train_step(render(s2), s2, aug_on, stats)
        if it % a.log_every == 0:
            cos = F.cosine_similarity(es, et).mean().item()
            print(f'  it {it}  cos {cos:.4f}  {(it + 1) / (time.time() - t0):.2f} it/s'
                  + (f'  rel {stats.get("rel", 0.) / (2 * (it + 1)):.5f}' if a.l_rel > 0 else '')
                  + (f'  relg {stats.get("relg", 0.) / (2 * (it + 1)):.5f}' if a.l_relg > 0 else '')
                  + (f'  adv {adv.pop_log()}' if adv_on else ''), flush=True)
    sched.step()
    acc = student_eval(); sm = summary(acc)
    rec = dict(epoch=ep, probs=run_p, aug=aug_on, minutes=round((time.time() - t0) / 60, 1),
               train_mse={c: round(v[0] / max(v[1], 1), 5) for c, v in stats.items() if isinstance(v, list)},
               counts={c: v[1] for c, v in stats.items() if isinstance(v, list)}, acc=acc, summary=sm)
    if aux is not None: rec['aux_loss'] = round(stats.get('aux', 0.) / (2 * a.iters), 4)
    if a.l_relg > 0: rec['relg_loss'] = round(stats.get('relg', 0.) / (2 * a.iters), 5)
    if a.l_rel > 0: rec['rel_loss'] = round(stats.get('rel', 0.) / (2 * a.iters), 5)
    if adv_on:
        rec['adv'] = adv.pop_log(); adv.grid(os.path.join(OUT, f'adv_grid_ep{ep}.png'))
    if a.adapt and ep + 1 >= a.warmup and CATS != ['general']:
        target, gap = weights_from(acc)
        if ep + 1 > a.warmup and set(probs) == set(target):      # limit the change per epoch
            target = {c: probs[c] + float(np.clip(target[c] - probs[c], -a.max_step, a.max_step)) for c in CATS}
            z = sum(target.values()); target = {c: v / z for c, v in target.items()}
        probs = target; rec['next_probs'] = probs; rec['gaps_A'] = gap
    hist.append(rec)
    json.dump(hist, open(log_path, 'w'), indent=1)
    torch.save(student.state_dict(), os.path.join(OUT, f'student_ep{ep}.pt'))
    full = dict(student=student.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, probs=probs,
                aux=aux.state_dict() if aux is not None else None, adv=adv.state() if adv is not None else None)
    torch.save(full, ck); torch.save(full, os.path.join(OUT, f'ckpt_ep{ep}.pt'))
    print(f'[{a.name}] epoch {ep}: {sm}  train_mse {rec["train_mse"]}  ({rec["minutes"]} min)', flush=True)
print('done', flush=True)
