from insightface.app import FaceAnalysis
from pathlib import Path
import numpy as np
import cv2
import csv

root = Path(__file__).resolve().parent
folder = root / "edited_20000"
originals = root / "pool_20000/images"

manifest_path = folder / "manifest.csv"
metrics_path = folder / "candidate_metrics.csv"
selected_path = folder / "selected_candidates.csv"

fields = [
    "filename", "source_id", "original_yaw", "alpha",
    "edited_yaw", "similarity", "detection_score"
]

with open(manifest_path) as f:
    records = list(csv.DictReader(f))

print("Candidates in manifest:", len(records), flush=True)

# Resume from previously completed measurements.
completed = {}

if metrics_path.exists():
    with open(metrics_path) as f:
        for r in csv.DictReader(f):
            completed[r["filename"]] = r

print("Previously evaluated:", len(completed), flush=True)

app = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=[
        "detection",
        "landmark_3d_68",
        "recognition"
    ],
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640, 640),
    det_thresh=0.25
)

def analyze(path):
    img = cv2.imread(str(path))

    if img is None:
        return None

    padded = cv2.copyMakeBorder(
        img, 96, 96, 96, 96,
        cv2.BORDER_CONSTANT,
        value=(127, 127, 127)
    )

    faces = app.get(padded, max_num=1)

    if not faces or faces[0].pose is None:
        return None

    return faces[0]

# Each source appears four times consecutively.
last_source = None
original_face = None

new_count = 0

with open(metrics_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)

    if metrics_path.stat().st_size == 0:
        writer.writeheader()

    for i, r in enumerate(records):
        filename = r["filename"]

        if filename in completed:
            continue

        source_id = int(r["source_id"])

        if source_id != last_source:
            original_path = (
                originals / f"{source_id:05d}.jpg"
            )

            original_face = analyze(original_path)
            last_source = source_id

        edited_path = folder / "images" / filename
        edited_face = analyze(edited_path)

        yaw = None
        similarity = None
        detection_score = None

        if edited_face is not None:
            yaw = float(edited_face.pose[1])
            detection_score = float(edited_face.det_score)

            if original_face is not None:
                a = original_face.normed_embedding
                b = edited_face.normed_embedding

                if a is not None and b is not None:
                    similarity = float(np.dot(a, b))

        writer.writerow({
            **r,
            "edited_yaw": yaw,
            "similarity": similarity,
            "detection_score": detection_score
        })

        new_count += 1

        if new_count % 100 == 0:
            f.flush()
            print(
                f"Evaluated {i+1}/{len(records)}",
                flush=True
            )

# Read all evaluation results.
with open(metrics_path) as f:
    results = list(csv.DictReader(f))

valid = [
    r for r in results
    if r["edited_yaw"] not in ("", "None")
    and r["similarity"] not in ("", "None")
]

print("\nEVALUATION RESULTS")
print("Total candidates:", len(records))
print("Successfully analyzed:", len(valid))
print("Failures:", len(results) - len(valid))

print("\nPOSE DISTRIBUTION")

for low, high in [
    (0, 30),
    (30, 45),
    (45, 55),
    (55, 65),
    (65, 180)
]:
    count = sum(
        low <= abs(float(r["edited_yaw"])) < high
        for r in valid
    )
    print(f"{low}-{high} degrees: {count}")

target = [
    r for r in valid
    if 45 <= abs(float(r["edited_yaw"])) < 55
]

print("\nTARGET POSE: 45-55 DEGREES")
print("Target candidates:", len(target))

for threshold in [0.3, 0.4, 0.5, 0.6]:
    accepted = [
        r for r in target
        if float(r["similarity"]) >= threshold
    ]

    unique = len(set(
        r["source_id"] for r in accepted
    ))

    print(
        f"Similarity >= {threshold}: "
        f"{len(accepted)} candidates, "
        f"{unique} unique sources"
    )

# Provisional selection:
# 45-55 yaw, similarity >= 0.5,
# highest similarity per original source.
best = {}

for r in target:
    if float(r["similarity"]) < 0.5:
        continue

    sid = int(r["source_id"])

    if (
        sid not in best or
        float(r["similarity"]) >
        float(best[sid]["similarity"])
    ):
        best[sid] = r

selected = list(best.values())
selected.sort(key=lambda r: int(r["source_id"]))

with open(selected_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)

print("\nFINAL FILTERED SELECTION")
print("Selected faces:", len(selected))
print("Unique sources:", len(best))
print("Saved metrics:", metrics_path)
print("Saved selection:", selected_path)
