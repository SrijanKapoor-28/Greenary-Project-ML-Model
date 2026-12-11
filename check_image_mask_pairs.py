
from pathlib import Path

ROOT = Path("deepglobe")
MASK_DIR = ROOT / "vegetation_masks"

def main():
    masks = {
        path.stem.removesuffix("_mask")
        for path in MASK_DIR.glob("*_mask.png")
    }

    print("Generated masks:", len(masks))

    total_images = 0
    total_matched = 0

    for split in ["train", "valid", "test"]:
        folder = ROOT / split

        images = [
            path for path in folder.glob("*_sat.jpg")
            if path.is_file()
        ]

        matched = [
            path for path in images
            if path.stem.removesuffix("_sat") in masks
        ]

        missing = len(images) - len(matched)

        print(f"\n{split.upper()}")
        print("Satellite images:", len(images))
        print("Matching masks:", len(matched))
        print("Images without masks:", missing)

        total_images += len(images)
        total_matched += len(matched)

    print("\nOVERALL")
    print("Total images:", total_images)
    print("Total matched:", total_matched)
    print("Total unmatched:", total_images - total_matched)

if __name__ == "__main__":
    main()
