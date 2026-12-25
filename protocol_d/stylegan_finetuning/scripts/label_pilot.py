import argparse
import csv
import random
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

parser = argparse.ArgumentParser()
parser.add_argument("--pilot-per-source", type=int, default=0)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "evaluation/pilot_comparison.zip"
OUTPUT = ROOT / "evaluation/pilot_comparison.csv"

FIELDS = [
    "image",
    "source",
    "pitch",
    "yaw",
    "roll",
    "age",
    "det_score",
    "status"
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Resume previous measurements automatically.
done = set()

if OUTPUT.exists():
    with open(OUTPUT, newline="") as f:
        for row in csv.DictReader(f):
            done.add(row["image"])

print("Previously labeled:", len(done), flush=True)

# Use the same models/settings as the earlier pose experiment.
app = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=[
        "detection",
        "landmark_3d_68",
        "genderage"
    ],
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640, 640),
    det_thresh=0.25
)

with zipfile.ZipFile(DATASET) as archive:

    paths = sorted(
        name for name in archive.namelist()
        if name.lower().endswith(".png")
    )

    # Select reproducible pilot samples from both sources.
    if args.pilot_per_source > 0:

        rng = random.Random(2021)
        selected = []

        for source in ["ffhq", "lpff"]:
            candidates = [
                p for p in paths
                if p.startswith(source + "/")
            ]

            selected.extend(
                rng.sample(
                    candidates,
                    min(args.pilot_per_source, len(candidates))
                )
            )

        paths = selected

    remaining = [p for p in paths if p not in done]

    print("Images in this run:", len(remaining), flush=True)

    is_new = not OUTPUT.exists()
    start = time.time()

    with open(OUTPUT, "a", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if is_new:
            writer.writeheader()

        for i, path in enumerate(remaining, start=1):

            row = {
                "image": path,
                "source": path.split("/")[0],
                "pitch": "",
                "yaw": "",
                "roll": "",
                "age": "",
                "det_score": "",
                "status": "no_face"
            }

            data = archive.read(path)
            img = cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if img is None:

                row["status"] = "decode_error"

            else:

                padded = cv2.copyMakeBorder(
                    img, 96, 96, 96, 96,
                    cv2.BORDER_CONSTANT,
                    value=(127, 127, 127)
                )

                faces = app.get(padded, max_num=1)

                if faces:

                    face = faces[0]

                    row["det_score"] = float(face.det_score)

                    if face.pose is not None:
                        pitch, yaw, roll = map(float, face.pose)

                        if np.isfinite([pitch, yaw, roll]).all():
                            row["pitch"] = pitch
                            row["yaw"] = yaw
                            row["roll"] = roll

                    if face.age is not None:
                        row["age"] = int(face.age)

                    row["status"] = (
                        "ok"
                        if row["yaw"] != "" and row["age"] != ""
                        else "missing_attribute"
                    )

            writer.writerow(row)

            if i % 100 == 0 or i == len(remaining):

                f.flush()

                elapsed = time.time() - start
                speed = i / max(elapsed, 1e-6)

                print(
                    f"{i}/{len(remaining)} | "
                    f"{speed:.2f} images/s",
                    flush=True
                )

    print("Saved:", OUTPUT)
