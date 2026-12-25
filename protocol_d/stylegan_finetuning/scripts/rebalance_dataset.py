import csv
import math
import zipfile
from pathlib import Path
from collections import Counter
from bisect import bisect_right

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "datasets/processed/combined_256.zip"
OUTPUT = ROOT / "datasets/processed/balanced_256.zip"
METADATA = ROOT / "metadata/yaw_age.csv"
TEMP = OUTPUT.with_suffix(".tmp")

if OUTPUT.exists():
    raise FileExistsError(f"Already exists: {OUTPUT}")

with open(METADATA, newline="") as f:
    rows = list(csv.DictReader(f))

labels = {r["image"]: r for r in rows}

assert len(labels) == len(rows) == 89590

def get_bin(row):
    if row["status"] != "ok":
        return None

    yaw = abs(float(row["yaw"]))
    age = int(row["age"])

    return (
        bisect_right([15, 30, 45, 60], yaw),
        bisect_right([13, 20, 40, 60], age)
    )

counts = Counter(
    get_bin(row)
    for row in rows
    if row["status"] == "ok"
)

n_max = max(counts.values())

weights = {}

for key, n in counts.items():

    cap = 2 if n < 20 else 6

    weights[key] = max(
        1,
        min(cap, round(math.sqrt(n_max / n)))
    )

print("Oversampling weights:")
for key in sorted(weights):
    print(
        key,
        "Unique images:", counts[key],
        "Weight:", weights[key],
        "Effective count:", counts[key] * weights[key]
    )

total = 0

with zipfile.ZipFile(INPUT) as src:

    images = [
        name for name in src.namelist()
        if name.lower().endswith(".png")
    ]

    assert set(images) == set(labels)

    with zipfile.ZipFile(
        TEMP,
        "w",
        compression=zipfile.ZIP_STORED
    ) as dst:

        for i, path in enumerate(images, start=1):

            row = labels[path]
            key = get_bin(row)

            # Retain incompletely labeled images at weight 1.
            weight = weights.get(key, 1)

            data = src.read(path)
            stem = path.rsplit(".", 1)[0]

            for j in range(weight):
                filename = f"{stem}__copy{j:02d}.png"
                dst.writestr(filename, data)
                total += 1

            if i % 5000 == 0:
                print(
                    f"Processed {i}/{len(images)} | "
                    f"Effective images: {total}",
                    flush=True
                )

TEMP.replace(OUTPUT)

with open(ROOT / "metadata/oversampling_weights.csv",
          "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "yaw_bin",
        "age_bin",
        "original_count",
        "weight",
        "effective_count"
    ])

    for key in sorted(weights):
        writer.writerow([
            key[0],
            key[1],
            counts[key],
            weights[key],
            counts[key] * weights[key]
        ])

print("\nRebalancing complete")
print("Original images:", len(images))
print("Effective images:", total)
print("Output:", OUTPUT)
print(f"Size: {OUTPUT.stat().st_size / 1024**3:.2f} GiB")
