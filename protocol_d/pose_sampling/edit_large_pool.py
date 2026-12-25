import torch
import pickle
import numpy as np
import csv
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthdistill/stylegan3"))
import dnnlib
import torch_utils

root = Path(__file__).resolve().parent
pool = root / "pool_20000"
out = root / "edited_20000"
images_dir = out / "images"
images_dir.mkdir(parents=True, exist_ok=True)

W = np.load(pool / "latents.npy")
direction = np.load(root / "pool_1024/yaw_direction.npy")

yaw = np.full(len(W), np.nan)

with open(pool / "pose_results.csv") as f:
    for r in csv.DictReader(f):
        if r["yaw"] not in ("", "None"):
            idx = int(Path(r["image"]).stem)
            yaw[idx] = float(r["yaw"])

selected = np.where(
    (np.abs(yaw) >= 25) &
    (np.abs(yaw) <= 40)
)[0]

print("Starting faces:", len(selected), flush=True)
print("Expected candidates:", len(selected) * 4, flush=True)

scale = float(np.std(W[:1024] @ direction))
strengths = [0.75, 1.0, 1.25, 1.5]

with open(root.parent / "synthdistill/stylegan2-ffhq-256x256.pkl", "rb") as f:
    G = pickle.load(f)["G_ema"]

G = G.eval().requires_grad_(False).to("cuda")

direction_t = torch.tensor(
    direction,
    dtype=torch.float32,
    device="cuda"
)

manifest = out / "manifest.csv"

# Resume safely if interrupted.
done = set()

if manifest.exists():
    with open(manifest) as f:
        for r in csv.DictReader(f):
            if (images_dir / r["filename"]).exists():
                done.add(r["filename"])

with open(manifest, "a", newline="") as f:
    writer = csv.writer(f)

    if manifest.stat().st_size == 0:
        writer.writerow([
            "filename", "source_id",
            "original_yaw", "alpha"
        ])

    with torch.no_grad():
        for j, idx in enumerate(selected):
            sign = 1 if yaw[idx] > 0 else -1

            base = torch.tensor(
                W[idx],
                dtype=torch.float32,
                device="cuda"
            ).view(1, 1, -1).repeat(1, G.num_ws, 1)

            for strength in strengths:
                alpha = sign * strength
                filename = f"{idx:05d}_{strength:.2f}.jpg"

                if filename in done:
                    continue

                edited = base.clone()
                edited[:, :4, :] += (
                    alpha * scale * direction_t
                )

                image = G.synthesis(
                    edited, noise_mode="const"
                )

                image = ((image.clamp(-1, 1) + 1) * 127.5)
                image = image.to(torch.uint8)[0]
                image = image.permute(1, 2, 0).cpu().numpy()

                Image.fromarray(image).save(
                    images_dir / filename,
                    quality=95,
                    subsampling=0
                )

                writer.writerow([
                    filename,
                    int(idx),
                    float(yaw[idx]),
                    alpha
                ])

            if (j + 1) % 100 == 0:
                f.flush()
                print(
                    f"Processed {j+1}/{len(selected)}",
                    flush=True
                )

print("\nGENERATION FINISHED")
print("Starting faces:", len(selected))
print("Expected total candidates:", len(selected) * 4)
print("Output:", out)
