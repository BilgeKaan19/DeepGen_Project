# precompute CLIP ViT-B/32 text embeddings (age prompts + attribute prompt pairs) and reference image
# embeddings for checking the TorchScript image encoder in .venv; run with .venv-label
import os, sys, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'results/age_diag')
from label_attributes import AGE_PROMPTS
from clip_attrs import BIN
import open_clip
model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); model.eval()
tok = open_clip.get_tokenizer('ViT-B-32')
with torch.no_grad():
    enc = lambda p: torch.nn.functional.normalize(model.encode_text(tok(p)), dim=-1).numpy()
    out = {'age_txt': enc([p for _, p in AGE_PROMPTS]), 'ages': np.array([a for a, _ in AGE_PROMPTS], np.float32),
           'attr_names': np.array(list(BIN))}
    for k, v in BIN.items(): out[f'txt_{k}'] = enc(list(v))
    imgs = np.load('data/synth_256k/images.npy', mmap_mode='r')[:16]
    x = torch.from_numpy(np.ascontiguousarray(imgs)).float() / 255.
    x = torch.nn.functional.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    out['ref_img_emb'] = torch.nn.functional.normalize(model.encode_image((x - mean) / std), dim=-1).numpy()
np.savez('results/age_mapper/clip_text.npz', **out); print('saved', {k: v.shape for k, v in out.items()})
