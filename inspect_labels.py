
from pathlib import Path
from PIL import Image
import numpy as np

files = [
    Path("datasets/OpenEarthMap_wo_xBD/aachen/labels/aachen_1.tif"),
    Path("datasets/OpenEarthMap_wo_xBD/aachen/images/aachen_1.tif"),
    Path("datasets/deepglobe/split/train/masks/100694_mask.png"),
    Path("datasets/deepglobe/split/train/images/100694_sat.jpg"),
]

for path in files:
    print("\n" + "=" * 60)
    print("FILE:", path)

    if not path.exists():
        print("NOT FOUND")
        continue

    with Image.open(path) as im:
        print("Format:", im.format)
        print("Mode:", im.mode)
        print("Dimensions:", im.size)

        arr = np.asarray(im.convert("RGB"))
        pixels = arr.reshape(-1, 3)

        colors, counts = np.unique(
            pixels, axis=0, return_counts=True
        )

        order = np.argsort(counts)[::-1]

        print("Most frequent RGB colors:")
        for idx in order[:15]:
            print(
                tuple(colors[idx]),
                "pixels:",
                int(counts[idx]),
                "percentage:",
                round(counts[idx] / len(pixels) * 100, 2)
            )
