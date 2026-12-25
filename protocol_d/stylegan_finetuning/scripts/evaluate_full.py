import sys
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent

sys.path.insert(0, str(PROJECT / "synthdistill/stylegan3"))

import legacy

MODELS = {
    "full_500": ROOT / "training-runs/full/00000-stylegan2-balanced_256-gpus1-batch16-gamma1/network-snapshot-000500.pkl",
    "full_1000": ROOT / "training-runs/full/00000-stylegan2-balanced_256-gpus1-batch16-gamma1/network-snapshot-001000.pkl"
}

OUTPUT = ROOT / "evaluation/full_comparison.zip"

N = 2000
BATCH = 32

rng = np.random.RandomState(2021)
latents = rng.randn(N, 512).astype(np.float32)

device = torch.device("cuda")

with zipfile.ZipFile(
    OUTPUT, "w", compression=zipfile.ZIP_STORED
) as archive:

    for name, checkpoint in MODELS.items():

        print(f"\nGenerating from {name}", flush=True)

        with open(checkpoint, "rb") as f:
            G = legacy.load_network_pkl(f)["G_ema"]

        G = G.eval().requires_grad_(False).to(device)

        with torch.inference_mode():

            for start in range(0, N, BATCH):

                z = torch.from_numpy(
                    latents[start:start+BATCH]
                ).to(device)

                images = G(
                    z,
                    None,
                    truncation_psi=1.0,
                    noise_mode="const"
                )

                images = (
                    images.permute(0, 2, 3, 1)
                    * 127.5 + 128
                ).clamp(0, 255).to(torch.uint8)

                images = images.cpu().numpy()

                for j, image in enumerate(images):

                    buffer = io.BytesIO()

                    Image.fromarray(image).save(
                        buffer,
                        format="PNG",
                        compress_level=1
                    )

                    archive.writestr(
                        f"{name}/{start+j:05d}.png",
                        buffer.getvalue()
                    )

                if start % 320 == 0:
                    print(f"{name}: {start}/{N}", flush=True)

        del G
        torch.cuda.empty_cache()

print("Saved:", OUTPUT)
