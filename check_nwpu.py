
from pathlib import Path

DATASET_DIR = Path(
    r"E:\up to date linux data\Greenary Project\NWPU-RESISC45"
)

if not DATASET_DIR.exists():
    print("ERROR: Dataset folder not found!")
    raise SystemExit

classes = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

print("Dataset path:", DATASET_DIR)
print("Number of classes:", len(classes))

total_images = 0

for folder in classes:
    image_count = sum(
        1 for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".tif", ".tiff"
        }
    )

    total_images += image_count
    print(f"{folder.name}: {image_count} images")

print("-" * 40)
print("Total images:", total_images)
