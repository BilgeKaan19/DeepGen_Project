'''Plain-PyTorch CLIP ViT-B/32 image encoder (OpenAI weights from ~/.cache/clip/ViT-B-32.pt), fp32 and
differentiable, for the training venv (torch 1.13, no open_clip). Text embeddings are precomputed by
clip_text.py in .venv-label.'''
import os
from collections import OrderedDict
import torch, torch.nn as nn, torch.nn.functional as F

PATH = os.path.expanduser('~/.cache/clip/ViT-B-32.pt')
MEAN = (0.48145466, 0.4578275, 0.40821073); STD = (0.26862954, 0.26130258, 0.27577711)


class QuickGELU(nn.Module):
    def forward(self, x): return x * torch.sigmoid(1.702 * x)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h); self.ln_1 = nn.LayerNorm(d); self.ln_2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(OrderedDict([('c_fc', nn.Linear(d, 4 * d)), ('gelu', QuickGELU()), ('c_proj', nn.Linear(4 * d, d))]))

    def forward(self, x):
        y = self.ln_1(x); x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, d, layers, h):
        super().__init__(); self.resblocks = nn.Sequential(*[Block(d, h) for _ in range(layers)])

    def forward(self, x): return self.resblocks(x)


class VisualViT(nn.Module):
    def __init__(self, width=768, layers=12, heads=12, patch=32, res=224, out=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, patch, patch, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros((res // patch) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width); self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width); self.proj = nn.Parameter(torch.zeros(width, out))
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1)); self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x01):
        '''x01: images in [0, 1] (B, 3, H, W) -> normalised embeddings (B, 512)'''
        x = F.interpolate(x01, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
        x = self.conv1((x - self.mean) / self.std).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.expand(len(x), 1, -1), x], 1) + self.positional_embedding
        x = self.transformer(self.ln_pre(x).transpose(0, 1)).transpose(0, 1)
        return F.normalize(self.ln_post(x[:, 0]) @ self.proj, dim=-1)


def load_clip_visual(dev, path=PATH, patch=32):
    '''patch=32: ViT-B/32 (default, am1/am2); path=~/.cache/clip/ViT-B-16.pt, patch=16: ViT-B/16 (am3 second age estimator)'''
    sd = torch.jit.load(os.path.expanduser(path), map_location='cpu').state_dict()
    v = VisualViT(patch=patch)
    v.load_state_dict({k[len('visual.'):]: t.float() for k, t in sd.items() if k.startswith('visual.')}, strict=False)
    return v.to(dev).eval().requires_grad_(False)
