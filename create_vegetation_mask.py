
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent / "deepglobe"
OUTPUT_ROOT = ROOT / "vegetation_masks"

SPLITS = ["train", "valid", "test"]


def create_vegetation_masks():
    total_processed = 0

    for split in SPLITS:
        input_folder = ROOT / split
        output_folder = OUTPUT_ROOT / split
        output_folder.mkdir(parents=True, exist_ok=True)

        mask_paths = sorted(input_folder.glob("*_mask.png"))

        if not mask_paths:
            print(f"{split}: No original masks found.")
            continue

        processed = 0

        for mask_path in mask_paths:
            # Skip already-generated binary masks if encountered.
            if mask_path.parent == output_folder:
                continue

            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("RGB"))

            # Original DeepGlobe color labels.
            forest = np.all(mask == [0, 255, 0], axis=2)
            rangeland = np.all(mask == [255, 0, 255], axis=2)

            vegetation = forest | rangeland
            binary_mask = vegetation.astype(np.uint8) * 255

            output_path = output_folder / mask_path.name

            Image.fromarray(binary_mask).save(output_path)
            processed += 1

        total_processed += processed
        print(f"{split}: generated {processed} masks.")

    print(f"\nTotal generated: {total_processed}")
    print("Output folder:", OUTPUT_ROOT.resolve())


if __name__ == "__main__":
    create_vegetation_masks()
