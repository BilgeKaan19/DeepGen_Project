# bm2: CLIP ViT-B/32 (OpenAI) text embeddings of extra expression attributes kept fixed by the balanced mapper
# (the linear age edit opens the mouth / bares teeth). Same format as results/age_mapper/clip_text.npz txt_* pairs
# (positive, negative). Run with .venv-label:  .venv-label/bin/python results/balanced_mapper/clip_text_bm2.py
import numpy as np, torch, open_clip
EXTRA = {'mouth_open': ('a photo of a face with an open mouth', 'a photo of a face with a closed mouth'),
         'teeth': ('a photo of a face showing teeth', 'a photo of a face with lips together')}
model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); model.eval()
tok = open_clip.get_tokenizer('ViT-B-32')
with torch.no_grad():
    out = {f'txt_{k}': torch.nn.functional.normalize(model.encode_text(tok(list(v))), dim=-1).numpy() for k, v in EXTRA.items()}
np.savez('results/balanced_mapper/clip_text_bm2.npz', **out); print('saved', {k: v.shape for k, v in out.items()})
