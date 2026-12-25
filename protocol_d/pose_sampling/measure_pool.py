from insightface.app import FaceAnalysis
from pathlib import Path
import cv2
import csv
import time

root = Path(__file__).resolve().parents[1]
pool = root / "pose_sampling/pool_20000"
old = root / "pose_sampling/pool_1024/pose_results.csv"

output = pool / "pose_results.csv"
fields = ["image", "pitch", "yaw", "roll", "bin"]

# Resume safely if the script was interrupted.
done = set()

if output.exists():
    with open(output) as f:
        for r in csv.DictReader(f):
            done.add(r["image"])
else:
    # Reuse previously measured yaw for the first 1024 faces.
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        with open(old) as previous:
            for r in csv.DictReader(previous):
                r["image"] = Path(r["image"]).stem + ".jpg"
                writer.writerow({k: r[k] for k in fields})
                done.add(r["image"])

print("Previously measured:", len(done), flush=True)

app = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection", "landmark_3d_68"],
    providers=["CPUExecutionProvider"]
)
app.prepare(
    ctx_id=-1,
    det_size=(640, 640),
    det_thresh=0.25
)

paths = sorted((pool / "images").glob("*.jpg"))
assert len(paths) == 20000, f"Found {len(paths)} images"

start = time.time()

with open(output, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)

    for i, path in enumerate(paths):
        if path.name in done:
            continue

        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Cannot read {path}")

        # Same padding method validated in our pilot.
        padded = cv2.copyMakeBorder(
            img, 96, 96, 96, 96,
            cv2.BORDER_CONSTANT,
            value=(127, 127, 127)
        )

        faces = app.get(padded, max_num=1)

        if faces and faces[0].pose is not None:
            pitch, yaw, roll = map(float, faces[0].pose)
            angle = abs(yaw)

            pose_bin = (
                0 if angle < 15 else
                1 if angle < 30 else
                2 if angle < 45 else 3
            )
        else:
            pitch = yaw = roll = pose_bin = ""

        writer.writerow({
            "image": path.name,
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "bin": pose_bin
        })

        if (i + 1) % 500 == 0:
            f.flush()
            print(
                f"Processed {i+1}/{len(paths)}",
                flush=True
            )

# Summarize the completed measurements.
counts = [0, 0, 0, 0]
failed = 0

with open(output) as f:
    rows = list(csv.DictReader(f))

for r in rows:
    if r["bin"] == "":
        failed += 1
    else:
        counts[int(r["bin"])] += 1

print("\nFINAL POSE DISTRIBUTION")

for label, count in zip(
    ["0-15", "15-30", "30-45", "45+"],
    counts
):
    print(f"{label}: {count}")

print("Analyzed:", len(rows))
print("Detection failures:", failed)
print("Saved:", output)
