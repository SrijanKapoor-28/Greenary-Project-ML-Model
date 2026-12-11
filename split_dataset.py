
from pathlib import Path
import random
import shutil

# Original dataset paths
image_dir = Path("deepglobe/train")
mask_dir = Path("deepglobe/vegetation_masks")

# New dataset paths
output_dir = Path("deepglobe/split")

random.seed(42)

# Find images that have matching masks
pairs = []

for image_path in image_dir.glob("*_sat.jpg"):
    mask_name = image_path.name.replace(
        "_sat.jpg", "_mask.png"
    )
    mask_path = mask_dir / mask_name

    if mask_path.exists():
        pairs.append((image_path, mask_path))

if len(pairs) < 2:
    raise RuntimeError(
        f"Not enough image-mask pairs found: {len(pairs)}"
    )

# Shuffle and split: 80% training, 20% validation
random.shuffle(pairs)

split_index = int(len(pairs) * 0.8)
train_pairs = pairs[:split_index]
valid_pairs = pairs[split_index:]

# Copy pairs into separate folders
for split_name, split_pairs in [
    ("train", train_pairs),
    ("valid", valid_pairs)
]:
    images_out = output_dir / split_name / "images"
    masks_out = output_dir / split_name / "masks"

    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    for image_path, mask_path in split_pairs:
        shutil.copy2(image_path, images_out / image_path.name)
        shutil.copy2(mask_path, masks_out / mask_path.name)

    print(f"{split_name}: {len(split_pairs)} image-mask pairs")

print("\nDataset split complete!")
print("Original files have not been deleted or modified.")

