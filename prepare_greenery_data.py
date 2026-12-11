
from pathlib import Path
import json
import shutil
import numpy as np
from PIL import Image

# =====================================================
# CONFIGURATION
# =====================================================

BASE = Path(__file__).resolve().parent

OEM_ROOT = BASE / "datasets" / "OpenEarthMap_wo_xBD"
DG_ROOT = BASE / "datasets" / "deepglobe"

OUTPUT = BASE / "prepared_data"

PATCH_SIZE = 256

EXTENSIONS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}


# =====================================================
# IMAGE HELPERS
# =====================================================

def read_rgb(path):
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def patch_positions(length):
    if length <= PATCH_SIZE:
        return [0]

    positions = list(range(0, length - PATCH_SIZE + 1, PATCH_SIZE))

    last = length - PATCH_SIZE
    if positions[-1] != last:
        positions.append(last)

    return positions


def save_patches(image, mask, prefix, split, stats):

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Image/mask mismatch: {image.shape[:2]} vs {mask.shape}"
        )

    h, w = mask.shape

    image_dir = OUTPUT / split / "images"
    mask_dir = OUTPUT / split / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for y in patch_positions(h):
        for x in patch_positions(w):

            img_patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            mask_patch = mask[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            ph = PATCH_SIZE - img_patch.shape[0]
            pw = PATCH_SIZE - img_patch.shape[1]

            if ph > 0 or pw > 0:

                img_patch = np.pad(
                    img_patch,
                    ((0, ph), (0, pw), (0, 0)),
                    mode="constant",
                    constant_values=0
                )

                mask_patch = np.pad(
                    mask_patch,
                    ((0, ph), (0, pw)),
                    mode="constant",
                    constant_values=255
                )

            valid = mask_patch != 255

            if not valid.any():
                stats["skipped_empty"] += 1
                continue

            name = f"{prefix}_y{y}_x{x}"

            Image.fromarray(img_patch).save(
                image_dir / f"{name}.jpg",
                quality=95
            )

            Image.fromarray(mask_patch).save(
                mask_dir / f"{name}.png"
            )

            stats["patches"] += 1
            stats["green_pixels"] += int(
                np.count_nonzero(mask_patch == 1)
            )
            stats["non_green_pixels"] += int(
                np.count_nonzero(mask_patch == 0)
            )
            stats["ignored_pixels"] += int(
                np.count_nonzero(mask_patch == 255)
            )


# =====================================================
# FILE INDEXING
# =====================================================

def build_file_index(folder, target_folder):

    index = {}

    for path in folder.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        if target_folder.lower() not in [
            part.lower() for part in path.parts
        ]:
            continue

        # Use stem so that .tif and .tiff extensions
        # can still be matched.
        key = path.stem.lower()

        index.setdefault(key, []).append(path)

    return index


def find_matching_file(index, stem, description):

    matches = index.get(stem.lower(), [])

    if not matches:
        return None

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous {description} filename: {stem}\n"
            + "\n".join(str(p) for p in matches)
        )

    return matches[0]


# =====================================================
# OPENEarthMAP MASK CONVERSION
# =====================================================

def read_oem_mask(path):

    with Image.open(path) as img:
        arr = np.array(img)

    if arr.ndim != 2:
        raise ValueError(
            f"Expected single-channel OEM mask: {path}"
        )

    unique = set(np.unique(arr).tolist())

    unexpected = unique - set(range(9))

    if unexpected:
        raise ValueError(
            f"Unexpected OEM class IDs in {path}: {unexpected}"
        )

    # 255 = ignored by default.
    result = np.full(arr.shape, 255, dtype=np.uint8)

    # Valid non-greenery classes.
    result[np.isin(arr, [1, 3, 4, 6, 7, 8])] = 0

    # Rangeland and Tree = greenery.
    result[np.isin(arr, [2, 5])] = 1

    return result


# =====================================================
# OPENEarthMAP PROCESSING
# =====================================================

def process_oem(split, stats):

    list_file = OEM_ROOT / f"{split}.txt"

    if not list_file.exists():
        raise FileNotFoundError(list_file)

    entries = [
        line.strip()
        for line in list_file.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    image_index = build_file_index(OEM_ROOT, "images")
    label_index = build_file_index(OEM_ROOT, "labels")

    print(
        f"\nOpenEarthMap {split}: "
        f"{len(entries)} source images"
    )

    missing = []

    for i, entry in enumerate(entries, 1):

        # Split entries may contain paths or just filenames.
        stem = Path(
            entry.replace("\\", "/")
        ).stem.lower()

        image_path = find_matching_file(
            image_index, stem, "image"
        )

        if image_path is None:
            missing.append({
                "entry": entry,
                "missing": "image"
            })
            continue

        # Match label in the same region.
        relative = image_path.relative_to(OEM_ROOT)
        parts = list(relative.parts)

        if "images" not in parts:
            raise ValueError(
                f"Invalid OEM image path: {image_path}"
            )

        parts[parts.index("images")] = "labels"

        label_folder = OEM_ROOT.joinpath(*parts[:-1])
        label_stem = image_path.stem.lower()

        possible_labels = [
            p for p in label_folder.iterdir()
            if p.is_file()
            and p.stem.lower() == label_stem
            and p.suffix.lower() in EXTENSIONS
        ]

        if len(possible_labels) == 0:
            missing.append({
                "entry": entry,
                "missing": "label",
                "image": str(image_path)
            })
            continue

        if len(possible_labels) > 1:
            raise ValueError(
                f"Multiple labels found for {image_path}"
            )

        label_path = possible_labels[0]

        image = read_rgb(image_path)
        mask = read_oem_mask(label_path)

        region = image_path.parent.parent.name

        prefix = (
            f"oem_{region}_{image_path.stem}"
        )

        save_patches(
            image, mask, prefix, split, stats
        )

        if i % 100 == 0:
            print(
                f"  Processed {i}/{len(entries)}"
            )

    if missing:
        OUTPUT.mkdir(parents=True, exist_ok=True)

        report_path = OUTPUT / f"missing_oem_{split}.json"

        report_path.write_text(
        json.dumps(missing, indent=4),
        encoding="utf-8"
        )

        print(
        f"\nWARNING: {len(missing)} OpenEarthMap "
        f"{split} entries could not be matched."
        )

        print(f"Missing files report: {report_path}")

        print("Continuing with available image-mask pairs.")


# =====================================================
# DEEPGLOBE MASK CONVERSION
# =====================================================

def read_deepglobe_mask(path):

    with Image.open(path) as img:
        arr = np.array(img)

    # Converted binary masks: 255=greenery, 0=other.
    if arr.ndim == 2:

        unique = set(np.unique(arr).tolist())

        if not unique.issubset({0, 255}):
            raise ValueError(
                f"Unexpected DeepGlobe mask values: "
                f"{unique} in {path}"
            )

        return (arr == 255).astype(np.uint8)

    # Original RGB palette support.
    if arr.ndim == 3 and arr.shape[2] >= 3:

        rgb = arr[:, :, :3]

        greenery = (
            np.all(rgb == [0, 255, 0], axis=2) |
            np.all(rgb == [255, 0, 255], axis=2)
        )

        known = (
            greenery |
            np.all(rgb == [0, 255, 255], axis=2) |
            np.all(rgb == [255, 255, 0], axis=2) |
            np.all(rgb == [0, 0, 255], axis=2) |
            np.all(rgb == [255, 255, 255], axis=2) |
            np.all(rgb == [0, 0, 0], axis=2)
        )

        result = np.full(
            rgb.shape[:2], 255, dtype=np.uint8
        )

        result[known] = 0
        result[greenery] = 1

        return result

    raise ValueError(
        f"Unsupported DeepGlobe mask: {path}"
    )


# =====================================================
# DEEPGLOBE PROCESSING
# =====================================================

def process_deepglobe(split, stats):

    folder_name = "valid" if split == "val" else "train"

    image_dir = (
        DG_ROOT / "split" / folder_name / "images"
    )

    mask_dir = (
        DG_ROOT / "split" / folder_name / "masks"
    )

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    if not mask_dir.exists():
        raise FileNotFoundError(mask_dir)

    image_files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    print(
        f"\nDeepGlobe {split}: "
        f"{len(image_files)} source images"
    )

    for i, image_path in enumerate(image_files, 1):

        image_stem = image_path.stem

        if image_stem.endswith("_sat"):
            mask_stem = image_stem[:-4] + "_mask"
        else:
            mask_stem = image_stem + "_mask"

        candidates = [
            p for p in mask_dir.iterdir()
            if p.is_file()
            and p.stem.lower() == mask_stem.lower()
            and p.suffix.lower() in EXTENSIONS
        ]

        if len(candidates) == 0:
            raise FileNotFoundError(
                f"Mask not found for {image_path.name}"
            )

        if len(candidates) > 1:
            raise ValueError(
                f"Multiple masks found for {image_path.name}"
            )

        mask_path = candidates[0]

        image = read_rgb(image_path)
        mask = read_deepglobe_mask(mask_path)

        prefix = f"deepglobe_{image_stem}"

        save_patches(
            image, mask, prefix, split, stats
        )

        if i % 100 == 0:
            print(
                f"  Processed {i}/{len(image_files)}"
            )

    print(f"DeepGlobe {split} completed.")


# =====================================================
# MAIN
# =====================================================

def main():

    if OUTPUT.exists():
        print("Existing prepared_data found.")
        print("Reprocessing available images and overwriting matching patches.")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)

    if not OEM_ROOT.exists():
        raise FileNotFoundError(OEM_ROOT)

    if not DG_ROOT.exists():
        raise FileNotFoundError(DG_ROOT)

    # Process each split.
    summary = {}

    for split in ["train", "val", "test"]:

        stats = {
            "patches": 0,
            "green_pixels": 0,
            "non_green_pixels": 0,
            "ignored_pixels": 0,
            "skipped_empty": 0
        }

        print("\n" + "=" * 50)
        print(f"PROCESSING {split.upper()}")
        print("=" * 50)

        process_oem(split, stats)

        # DeepGlobe has no test split.
        if split in ["train", "val"]:
            process_deepglobe(split, stats)

        total = (
            stats["green_pixels"] +
            stats["non_green_pixels"]
        )

        stats["greenery_percentage"] = (
            round(
                stats["green_pixels"] / total * 100,
                2
            )
            if total else 0
        )

        summary[split] = stats

        print("\nSUMMARY:")
        print(json.dumps(stats, indent=4))

    OUTPUT.mkdir(parents=True, exist_ok=True)

    summary_path = (
        OUTPUT / "preparation_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print(f"Output folder: {OUTPUT}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
