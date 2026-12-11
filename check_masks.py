from pathlib import Path
import numpy as np
from PIL import Image

# Folder containing the generated binary vegetation masks
MASK_FOLDER = Path("deepglobe/vegetation_masks")


def check_masks():
    masks = sorted(MASK_FOLDER.glob("*_mask.png"))

    if not masks:
        print("No masks found!")
        print("Expected folder:", MASK_FOLDER.resolve())
        return

    total_pixels = 0
    vegetation_pixels = 0

    for mask_path in masks:
        # Open each mask as grayscale
        mask = np.asarray(
            Image.open(mask_path).convert("L")
        )

        # White pixels (255) represent vegetation
        vegetation_pixels += np.count_nonzero(mask >= 128)
        total_pixels += mask.size

    percentage = (
        vegetation_pixels / total_pixels
    ) * 100

    print("Masks checked:", len(masks))
    print(f"Vegetation pixels: {vegetation_pixels:,}")
    print(f"Total pixels: {total_pixels:,}")
    print(f"Overall vegetation percentage: {percentage:.2f}%")


if __name__ == "__main__":
    check_masks()
