from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image


# Dataset folder
TRAIN_FOLDER = Path("deepglobe/train")


def inspect_dataset():

    # Find the first satellite image
    image_files = sorted(
        TRAIN_FOLDER.glob("*_sat.jpg")
    )

    if not image_files:
        raise FileNotFoundError(
            f"No satellite images found in: "
            f"{TRAIN_FOLDER.resolve()}"
        )

    image_path = image_files[0]

    # Find its matching original mask
    mask_name = image_path.name.replace(
        "_sat.jpg",
        "_mask.png"
    )

    mask_path = TRAIN_FOLDER / mask_name

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Matching mask not found: {mask_path}"
        )

    # Open image and mask
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("RGB")

    print("Satellite image:", image_path)
    print("Mask:", mask_path)

    print("\nSatellite dimensions:", image.size)
    print("Mask dimensions:", mask.size)

    # Convert mask to a NumPy array
    mask_array = np.asarray(mask)

    # Count unique RGB colours
    colours, counts = np.unique(
        mask_array.reshape(-1, 3),
        axis=0,
        return_counts=True
    )

    total_pixels = mask_array.shape[0] * mask_array.shape[1]

    print("\nColours found in original mask:")

    for colour, count in zip(colours, counts):
        percentage = (count / total_pixels) * 100

        rgb = tuple(int(value) for value in colour)

        print(
            f"RGB {rgb}: {percentage:.2f}%"
        )

    print("\nDataset inspection complete.")


if __name__ == "__main__":
    inspect_dataset()
