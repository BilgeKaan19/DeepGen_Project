import csv
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
pool = root / "pool_20000"
selected_file = root / "edited_20000/selected_candidates.csv"

# Exclude sources used to create the selected edited faces.
with open(selected_file) as f:
    excluded = {
        int(r["source_id"])
        for r in csv.DictReader(f)
    }

bins = {0: [], 1: [], 2: [], 3: []}

with open(pool / "pose_results.csv") as f:
    for r in csv.DictReader(f):
        if r["yaw"] in ("", "None"):
            continue

        idx = int(Path(r["image"]).stem)

        if idx in excluded:
            continue

        angle = abs(float(r["yaw"]))

        b = (
            0 if angle < 15 else
            1 if angle < 30 else
            2 if angle < 45 else 3
        )

        bins[b].append(idx)

rng = np.random.default_rng(2026)
probe = []

for b in range(4):
    assert len(bins[b]) >= 64, (
        f"Not enough faces in pose bin {b}"
    )

    chosen = rng.choice(
        bins[b], size=64, replace=False
    )

    probe.append(chosen)

    print(
        f"Bin {b}: {len(bins[b])} available, "
        f"64 selected"
    )

probe = np.stack(probe)

np.save(root / "probe_indices_c.npy", probe)

print("\nProbe shape:", probe.shape)
print("Saved: pose_sampling/probe_indices_c.npy")
