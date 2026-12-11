
from pathlib import Path
from PIL import Image
import numpy as np

OUTPUT = Path("dataset_previews")
OUTPUT.mkdir(exist_ok=True)

def save_preview(image_path, mask_path, output_path, dataset):
    image = Image.open(image_path).convert("RGB")
    mask = np.asarray(Image.open(mask_path))

    if dataset == "openearthmap":
        # IDs 2 = Rangeland, 5 = Tree
        greenery = np.isin(mask, [2, 5])
        valid = np.isin(mask, range(1, 9))

    elif dataset == "deepglobe":
        # Existing binary mask: 255 = greenery
        greenery = mask == 255
        valid = np.isin(mask, [0, 255])

    else:
        raise ValueError("Unknown dataset")

    binary = np.zeros(mask.shape, dtype=np.uint8)
    binary[greenery] = 255

    # Unknown pixels are shown as gray for inspection.
    binary[~valid] = 128

    binary_image = Image.fromarray(binary, mode="L")

    # Red overlay on greenery for easy visual inspection.
    overlay = np.asarray(image).copy()
    overlay[greenery] = (
        0.5 * overlay[greenery] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    Image.fromarray(overlay).save(
        output_path.with_name(output_path.stem + "_overlay.png")
    )

    # Side-by-side: image, original mask, converted mask.
    original_mask = Image.fromarray(mask.astype(np.uint8), mode="L")
    original_mask = original_mask.resize(image.size)

    binary_image = binary_image.resize(image.size)

    canvas = Image.new("RGB", (image.width * 3, image.height))
    canvas.paste(image, (0, 0))
    canvas.paste(original_mask.convert("RGB"), (image.width, 0))
    canvas.paste(binary_image.convert("RGB"), (image.width * 2, 0))

    canvas.save(output_path)

    print("Saved:", output_path)
    print("Greenery:", round(greenery.mean() * 100, 2), "%")
    print("Ignored:", round((~valid).mean() * 100, 2), "%")


# OpenEarthMap
save_preview(
    "datasets/OpenEarthMap_wo_xBD/aachen/images/aachen_1.tif",
    "datasets/OpenEarthMap_wo_xBD/aachen/labels/aachen_1.tif",
    OUTPUT / "openearthmap_preview.png",
    "openearthmap"
)

# DeepGlobe
save_preview(
    "datasets/deepglobe/split/train/images/100694_sat.jpg",
    "datasets/deepglobe/split/train/masks/100694_mask.png",
    OUTPUT / "deepglobe_preview.png",
    "deepglobe"
)
