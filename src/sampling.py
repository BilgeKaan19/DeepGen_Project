"""
Noise / direction strategies for the re-sampling step

    w' = w + coef * resampling_coef * noise(w),    coef = (cos(student, teacher) + 1) / 2

`isotropic` is the original SynthDistill rule (noise ~ N(0, I)). New strategies are
registered with @register and receive (w, ctx) where w is (N, w_dim) and ctx holds
shared state (device, w_dim, W statistics, ...). Planned additions: PCA (GANSpace)
directions, attribute directions (pose, age).

Strategies built on _MahaStrategy take their step as a Mahalanobis length in W (--noise_maha),
because the analysis showed that Euclidean length is misleading in W: N(0, I) mostly moves w
along directions the generator ignores.
"""
import numpy as np
import torch

STRATEGIES = {}


def register(name):
    def deco(cls):
        STRATEGIES[name] = cls
        return cls
    return deco


class Strategy:
    needs_w_stats = False

    def __init__(self, ctx):
        self.ctx = ctx

    def __call__(self, w):
        raise NotImplementedError


@register('isotropic')
class Isotropic(Strategy):
    """Original rule: N(0, I) in W. Note: W itself only has std ~0.41 per dimension."""

    def __call__(self, w):
        # identical call to the original code -> identical random stream
        return torch.randn(w.shape[0], self.ctx['w_dim'], device=self.ctx['device'])


@register('wcov')
class WCovariance(Strategy):
    """N(0, Sigma_W): noise shaped like the distribution of W (stays closer to the generator's manifold)."""
    needs_w_stats = True

    def __init__(self, ctx):
        super().__init__(ctx)
        cov = torch.as_tensor(ctx['w_cov'], dtype=torch.float64)
        cov = cov + 1e-6 * torch.eye(cov.shape[0], dtype=torch.float64)
        self.L = torch.linalg.cholesky(cov).float().to(ctx['device'])

    def __call__(self, w):
        return torch.randn(w.shape[0], self.ctx['w_dim'], device=self.ctx['device']) @ self.L.T


def _unit_maha(d, prec):
    """Rescale rows of d to Mahalanobis length 1 under the W distribution."""
    return d / torch.sqrt(((d @ prec) * d).sum(1, keepdim=True)).clamp_min(1e-12)


class _MahaStrategy(Strategy):
    """Base for strategies whose step is given as a Mahalanobis length in W (--noise_maha)."""
    needs_w_stats = True
    default_maha = None

    def __init__(self, ctx):
        super().__init__(ctx)
        cov = torch.as_tensor(ctx['w_cov'], dtype=torch.float64)
        cov = cov + 1e-6 * torch.eye(cov.shape[0], dtype=torch.float64)
        self.cov = cov.float().to(ctx['device'])
        self.prec = torch.linalg.inv(cov).float().to(ctx['device'])
        self.maha = ctx.get('noise_maha') or self.default_maha

    def scale(self, d):
        return _unit_maha(d, self.prec) * self.maha


@register('idsub')
class IdentitySubspace(_MahaStrategy):
    """Random direction inside the top-k identity-sensitive W subspace (from analyze_latent.py:
    teacher-Jacobian eigen-directions in whitened W). Changes identity most per unit of W variation."""
    default_maha = 6.0
    needs_directions = True

    def __init__(self, ctx, k=20):
        super().__init__(ctx)
        d = np.load(ctx['directions'])['identity_dirs'][:k]
        self.dirs = torch.as_tensor(d, dtype=torch.float32, device=ctx['device'])

    def __call__(self, w):
        return self.scale(torch.randn(w.shape[0], self.dirs.shape[0], device=self.ctx['device']) @ self.dirs)


@register('grad')
class LossGradient(_MahaStrategy):
    """Adversarial / hard-sample direction: natural gradient Sigma_W * d(student-teacher MSE)/dw,
    computed per sample (one extra backward through StyleGAN, teacher and student)."""
    default_maha = 4.0   # analysis on the converged student peaked at 16; early in training >4 overshoots into broken faces
    needs_loss_grad = True

    def __call__(self, w):
        g = self.ctx['loss_grad'](w)
        return self.scale(g @ self.cov)


CATEGORIES = ('general', 'pose', 'age')


@register('categories')
class CategoryMix(_MahaStrategy):
    """Each sample is re-sampled along one category, chosen with probabilities ctx['category_weights']:
      general : the original isotropic N(0, I)
      pose    : along the yaw direction, away from frontal (sign of the predicted yaw of w)
      age     : along the age direction, random sign
    pose/age steps are drawn so that the predicted attribute change is step_std * U(0.5, 1.5) attribute stds
    (step_std = 1; at 3 stds faces break);
    a small N(0, Sigma_W) jitter (Mahalanobis 2) keeps them diverse. Directions come from find_attr_directions.py."""
    needs_attr_dirs = True
    default_maha = 2.0          # jitter only

    def __init__(self, ctx, step_std=1.0):
        super().__init__(ctx)
        a = np.load(ctx['attr_dirs'])
        dev = ctx['device']
        t = lambda k: torch.as_tensor(a[k], dtype=torch.float32, device=dev)
        self.yaw_dir, self.age_dir = t('yaw_dir'), t('age_dir')
        self.yaw_beta, self.yaw_b = t('yaw_beta'), float(a['yaw_b'])
        # W step (along the unit direction) giving step_std attribute standard deviations of change
        self.yaw_step = step_std * float(a['yaw_std']) / float(a['yaw_gain'])
        self.age_step = step_std * float(a['age_std']) / float(a['age_gain'])
        wts = ctx['category_weights']
        self.p = torch.tensor([wts.get(c, 0.0) for c in CATEGORIES], dtype=torch.float32)
        self.p = self.p / self.p.sum()
        self.L = torch.linalg.cholesky(self.cov.double() + 1e-6 * torch.eye(self.cov.shape[0], device=self.cov.device,
                                                                             dtype=torch.float64)).float()
        self.last_counts = None

    def __call__(self, w):
        n, dev = w.shape[0], self.ctx['device']
        cat = torch.multinomial(self.p, n, replacement=True).to(dev)
        self.last_counts = torch.bincount(cat, minlength=len(CATEGORIES)).tolist()
        iso = torch.randn(n, self.ctx['w_dim'], device=dev)
        jitter = self.scale(torch.randn(n, self.ctx['w_dim'], device=dev) @ self.L.T)
        mag = 0.5 + torch.rand(n, 1, device=dev)
        yaw_pred = w @ self.yaw_beta + self.yaw_b
        rnd_sign = torch.randint(0, 2, (n,), device=dev).float() * 2 - 1
        yaw_sign = torch.where(yaw_pred.abs() > 0.05, torch.sign(yaw_pred), rnd_sign).unsqueeze(1)
        pose = yaw_sign * self.yaw_step * mag * self.yaw_dir + jitter
        age = rnd_sign.unsqueeze(1) * self.age_step * mag * self.age_dir + jitter
        c = cat.unsqueeze(1)
        return torch.where(c == 0, iso, torch.where(c == 1, pose, age))


def make_strategy(name, ctx):
    if name not in STRATEGIES:
        raise ValueError(f'unknown noise strategy {name!r}; available: {sorted(STRATEGIES)}')
    return STRATEGIES[name](ctx)


def load_w_stats(path):
    d = np.load(path)
    return d['mean'], d['cov']
