from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class GreeneryDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        image_size=256
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        # Find all satellite images
        self.images = sorted(
            self.image_dir.glob("*_sat.jpg")
        )

        # Keep only images that have matching binary masks
        self.images = [
            image_path
            for image_path in self.images
            if (
                self.mask_dir
                / image_path.name.replace(
                    "_sat.jpg",
                    "_mask.png"
                )
            ).exists()
        ]

        if not self.images:
            raise RuntimeError(
                "No matching image-mask pairs found.\n"
                f"Image folder: {self.image_dir.resolve()}\n"
                f"Mask folder: {self.mask_dir.resolve()}"
            )

        print(
            f"Matching image-mask pairs: {len(self.images)}"
        )

    def __len__(self):
        # Total number of valid image-mask pairs
        return len(self.images)

    def __getitem__(self, index):

        # Get the satellite image path
        image_path = self.images[index]

        # Find its corresponding vegetation mask
        mask_name = image_path.name.replace(
            "_sat.jpg",
            "_mask.png"
        )

        mask_path = self.mask_dir / mask_name

        # ---------------- IMAGE PROCESSING ----------------

        image = Image.open(image_path).convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR
        )

        # Convert pixels from 0-255 to 0-1
        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )

        # Change shape from (H, W, C) to (C, H, W)
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        # ---------------- MASK PROCESSING ----------------

        mask = Image.open(mask_path).convert("L")

        # Nearest-neighbor preserves binary mask labels
        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST
        )

        mask_array = np.asarray(
            mask,
            dtype=np.uint8
        )

        # Black = 0 (non-vegetation)
        # White = 1 (vegetation)
        mask_array = (
            mask_array >= 128
        ).astype(np.int64)

        mask_tensor = torch.from_numpy(
            mask_array.copy()
        )

        return image_tensor, mask_tensor


# ---------------- TEST DATASET ----------------

if __name__ == "__main__":

    dataset = GreeneryDataset(
        image_dir="deepglobe/train",
        mask_dir="deepglobe/vegetation_masks",
        image_size=256
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    images, masks = next(iter(loader))

    print("\nDataset test successful!")
    print("Image batch shape:", images.shape)
    print("Mask batch shape:", masks.shape)

    print(
        "Image values:",
        images.min().item(),
        "to",
        images.max().item()
    )

    print(
        "Mask classes:",
        torch.unique(masks).tolist()
    )
