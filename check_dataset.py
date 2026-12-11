
from pathlib import Path
from collections import Counter
from torchvision import datasets

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "image_type_dataset"

for split in ["train", "valid", "test"]:
    folder = DATASET_DIR / split

    print(f"\n--- {split.upper()} ---")

    if not folder.exists():
        print("Folder missing:", folder)
        continue

    dataset = datasets.ImageFolder(folder)
    counts = Counter(label for _, label in dataset.samples)

    print("Total:", len(dataset))
    print("Class mapping:", dataset.class_to_idx)

    for name, index in dataset.class_to_idx.items():
        print(f"{name}: {counts[index]}")
