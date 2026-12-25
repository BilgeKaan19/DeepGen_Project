import io
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "ffhq": ROOT / "datasets/raw/FFHQ_256.zip",
    "lpff": ROOT / "datasets/raw/LPFF_stylegan.zip",
}

OUTPUT = ROOT / "datasets/processed/combined_256.zip"
TEMP = OUTPUT.with_suffix(".tmp")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    raise FileExistsError(f"Output already exists: {OUTPUT}")

counts = {}

with zipfile.ZipFile(TEMP, "w", compression=zipfile.ZIP_STORED) as target:

    for source, path in SOURCES.items():

        print(f"\nProcessing {source.upper()}...", flush=True)
        count = 0
        seen = set()

        with zipfile.ZipFile(path) as archive:

            images = sorted(
                name for name in archive.namelist()
                if name.lower().endswith((".png", ".jpg", ".jpeg"))
            )

            for name in images:

                data = archive.read(name)

                with Image.open(io.BytesIO(data)) as image:

                    if (
                        image.size == (256, 256)
                        and image.mode == "RGB"
                        and image.format == "PNG"
                    ):
                        output_data = data
                    else:
                        image = image.convert("RGB")

                        if image.size != (256, 256):
                            image = image.resize(
                                (256, 256),
                                Image.Resampling.LANCZOS
                            )

                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        output_data = buffer.getvalue()

                filename = f"{source}/{Path(name).stem}.png"

                if filename in seen:
                    raise ValueError(f"Duplicate image: {filename}")

                seen.add(filename)
                target.writestr(filename, output_data)
                count += 1

                if count % 1000 == 0:
                    print(
                        f"{source}: {count}/{len(images)}",
                        flush=True
                    )

        counts[source] = count

expected = {"ffhq": 70000, "lpff": 19590}

if counts != expected:
    raise RuntimeError(f"Unexpected image counts: {counts}")

TEMP.replace(OUTPUT)

print("\nPreparation complete")
print("FFHQ:", counts["ffhq"])
print("LPFF:", counts["lpff"])
print("Total:", sum(counts.values()))
print("Output:", OUTPUT)
print(f"Size: {OUTPUT.stat().st_size / 1024**3:.2f} GiB")
