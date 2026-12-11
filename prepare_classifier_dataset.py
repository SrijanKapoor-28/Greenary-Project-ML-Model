
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
EUROSAT = ROOT / "EuroSAT_RGB"
DEEPGLOBE = ROOT / "deepglobe"
DATASET = ROOT / "image_type_dataset"
INCOMING = DATASET / "incoming_non_satellite"

random.seed(42)

# Keep the original DeepGlobe splits separate.
for split in ("train", "valid", "test"):
    source = DEEPGLOBE / split
    destination = DATASET / split / "satellite"
    destination.mkdir(parents=True, exist_ok=True)

    if source.exists():
        images = sorted(source.glob("*_sat.jpg"))

        for image in images:
            shutil.copy2(image, destination / image.name)

        print(f"DeepGlobe {split}: {len(images)} images")
    else:
        print(f"DeepGlobe split not found: {source}")

# Find EuroSAT's class folders, including a possible nested 2750 folder.
class_dirs = sorted(
    p for p in EUROSAT.rglob("*")
    if p.is_dir()
    and any(
        f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for f in list(p.iterdir())[:20]
    )
)

if not class_dirs:
    raise FileNotFoundError(
        f"No EuroSAT class folders found inside {EUROSAT}. "
        "Check the extracted folder location."
    )

# Select up to 300 images per class.
splits = {"train": [], "valid": [], "test": []}

for class_dir in class_dirs:
    images = [
        p for p in class_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    random.shuffle(images)
    images = images[:300]

    n = len(images)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)

    splits["train"].extend(images[:train_end])
    splits["valid"].extend(images[train_end:valid_end])
    splits["test"].extend(images[valid_end:])

# Copy EuroSAT into the satellite class.
for split, images in splits.items():
    destination = DATASET / split / "satellite"
    destination.mkdir(parents=True, exist_ok=True)

    for i, image in enumerate(images):
        name = f"eurosat_{i:05d}_{image.name}"
        shutil.copy2(image, destination / name)

    print(f"EuroSAT {split}: {len(images)} images")

# Organize non-satellite images, if you have collected them.
extensions = {".jpg", ".jpeg", ".png", ".webp"}
negatives = [
    p for p in INCOMING.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

if not negatives:
    print(
        "\nNo non-satellite images found yet. "
        "Collect them before training the classifier."
    )
else:
    random.shuffle(negatives)

    n = len(negatives)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)

    negative_splits = {
        "train": negatives[:train_end],
        "valid": negatives[train_end:valid_end],
        "test": negatives[valid_end:],
    }

    for split, images in negative_splits.items():
        destination = DATASET / split / "non_satellite"
        destination.mkdir(parents=True, exist_ok=True)

        for i, image in enumerate(images):
            shutil.copy2(
                image,
                destination / f"negative_{i:05d}_{image.name}"
            )

        print(f"Non-satellite {split}: {len(images)} images")

print("\nDataset preparation finished.")
