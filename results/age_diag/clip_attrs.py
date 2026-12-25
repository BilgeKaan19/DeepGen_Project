'''
CLIP zero-shot attribute scores (age + binary attributes) for face crops. Run with .venv-label (CPU).
  label : the 30k labelled faces of data/synth_256k  -> results/age_diag/attrs_extra.npz
  eval  : the age-walk crops from disent.py          -> results/age_diag/disent_clip.npz
    .venv-label/bin/python results/age_diag/clip_attrs.py label|eval
'''
import os, sys, numpy as np, torch
sys.path.insert(0, os.getcwd()); torch.set_num_threads(32)
from label_attributes import AGE_PROMPTS

BIN = {'glasses': ('a photo of a face wearing eyeglasses', 'a photo of a face without eyeglasses'),
       'male': ('a photo of the face of a man', 'a photo of the face of a woman'),
       'beard': ('a photo of a face with a beard or mustache', 'a photo of a face with no facial hair'),
       'bald': ('a photo of a bald person', 'a photo of a person with a full head of hair'),
       'smile': ('a photo of a smiling face', 'a photo of a face with a neutral expression')}


@torch.no_grad()
def scores(imgs, bs=256):           # imgs: (N, 112, 112, 3) uint8
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); model.eval()
    tok = open_clip.get_tokenizer('ViT-B-32')
    enc = lambda p: torch.nn.functional.normalize(model.encode_text(tok(p)), dim=-1)
    ta = enc([p for _, p in AGE_PROMPTS]); ages = torch.tensor([a for a, _ in AGE_PROMPTS], dtype=torch.float32)
    tb = {k: enc(list(v)) for k, v in BIN.items()}
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    out = {k: [] for k in ['age', *BIN]}
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[s:s + bs])).permute(0, 3, 1, 2).float() / 255.
        x = torch.nn.functional.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
        f = torch.nn.functional.normalize(model.encode_image((x - mean) / std), dim=-1)
        out['age'].append((100. * f @ ta.T).softmax(-1) @ ages)
        for k, t in tb.items():
            out[k].append((100. * f @ t.T).softmax(-1)[:, 0])
        if (s // bs) % 20 == 0:
            print(f'   {s}/{len(imgs)}', flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


if __name__ == '__main__':
    if sys.argv[1] == 'label':
        a = np.load('data/synth_256k/attributes.npz')
        imgs = np.load('data/synth_256k/images.npy', mmap_mode='r')
        idx = a['idx']; o = np.argsort(idx); idx = idx[o]
        r = scores(np.ascontiguousarray(imgs[idx]).transpose(0, 2, 3, 1))
        np.savez('results/age_diag/attrs_extra.npz', idx=idx, **r)
        for k, v in r.items():
            print(k, f'mean {v.mean():.3f}', '' if k == 'age' else f'frac>0.5 {(v > 0.5).mean():.3f}')
    else:
        c = np.load('results/age_diag/disent_crops.npy')            # (V, S, N, 112, 112, 3)
        r = scores(c.reshape(-1, 112, 112, 3))
        np.savez('results/age_diag/disent_clip.npz', **{k: v.reshape(c.shape[:3]) for k, v in r.items()})
        print('saved')
