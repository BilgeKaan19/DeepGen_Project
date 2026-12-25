# am3: CLIP ViT-B/16 (OpenAI, ~/.cache/clip/ViT-B-16.pt) text embeddings of the v2 age prompts, used as a second,
# independent apparent-age estimator, plus reference image embeddings for checking clipvit.py; run with .venv-label
import os, sys, numpy as np, torch
sys.path.insert(0, os.getcwd())
from label_attributes import AGE_PROMPTS
import open_clip
from open_clip.openai import load_openai_model
PROMPTS = AGE_PROMPTS + [(70, 'a photo of the face of a person in their seventies'),
                         (85, 'a photo of the face of a very old person in their eighties')]      # = clip_text_v2.npz
model = load_openai_model(os.path.expanduser('~/.cache/clip/ViT-B-16.pt'), device='cpu').eval()
tok = open_clip.get_tokenizer('ViT-B-16')
with torch.no_grad():
    enc = lambda p: torch.nn.functional.normalize(model.encode_text(tok(p)).float(), dim=-1).numpy()
    out = {'age_txt': enc([p for _, p in PROMPTS]), 'ages': np.array([a for a, _ in PROMPTS], np.float32)}
    imgs = np.load('data/synth_256k/images.npy', mmap_mode='r')[:16]
    x = torch.from_numpy(np.ascontiguousarray(imgs)).float() / 255.
    x = torch.nn.functional.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    out['ref_img_emb'] = torch.nn.functional.normalize(model.encode_image((x - mean) / std).float(), dim=-1).numpy()
np.savez('results/age_mapper/clip_text_b16.npz', **out); print('saved', {k: v.shape for k, v in out.items()})
