from pathlib import Path
import json
import shutil
import random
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

def process_oem(split, stats, entries_override=None):

    if entries_override is None:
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
    else:
        entries = list(entries_override)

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

def process_deepglobe(split, stats, image_files_override=None):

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

    if image_files_override is None:
        image_files = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )
    else:
        image_files = list(image_files_override)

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

def make_stats():
    return {
        "patches": 0,
        "green_pixels": 0,
        "non_green_pixels": 0,
        "ignored_pixels": 0,
        "skipped_empty": 0
    }


def finish_stats(stats):
    total = stats["green_pixels"] + stats["non_green_pixels"]
    stats["greenery_percentage"] = (
        round(stats["green_pixels"] / total * 100, 2)
        if total else 0
    )
    return stats


def main():

    if not OEM_ROOT.exists():
        raise FileNotFoundError(OEM_ROOT)

    if not DG_ROOT.exists():
        raise FileNotFoundError(DG_ROOT)

    # Rebuild output from scratch to prevent stale patches from old runs.
    if OUTPUT.exists():
        print("Removing old prepared_data folder...")
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Read the original OpenEarthMap TRAIN list. We will reserve 10%
    # of source images for testing BEFORE extracting any patches.
    oem_train_file = OEM_ROOT / "train.txt"
    if not oem_train_file.exists():
        raise FileNotFoundError(oem_train_file)

    oem_train_entries = [
        line.strip()
        for line in oem_train_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    # DeepGlobe has train/valid only. Reserve 10% of its TRAIN images for test.
    dg_train_dir = DG_ROOT / "split" / "train" / "images"
    if not dg_train_dir.exists():
        raise FileNotFoundError(dg_train_dir)

    dg_train_files = sorted(
        p for p in dg_train_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    rng = random.Random(42)
    rng.shuffle(oem_train_entries)
    rng.shuffle(dg_train_files)

    oem_test_count = max(1, round(len(oem_train_entries) * 0.10))
    dg_test_count = max(1, round(len(dg_train_files) * 0.10))

    oem_test_entries = oem_train_entries[:oem_test_count]
    oem_train_remaining = oem_train_entries[oem_test_count:]

    dg_test_files = dg_train_files[:dg_test_count]
    dg_train_remaining = dg_train_files[dg_test_count:]

    print("\nSOURCE-LEVEL SPLIT")
    print(f"OpenEarthMap train sources: {len(oem_train_remaining)}")
    print(f"OpenEarthMap held-out test sources: {len(oem_test_entries)}")
    print(f"DeepGlobe train sources: {len(dg_train_remaining)}")
    print(f"DeepGlobe held-out test sources: {len(dg_test_files)}")
    print("Random seed: 42")

    summary = {}

    # TRAIN
    print("\n" + "=" * 50)
    print("PROCESSING TRAIN")
    print("=" * 50)
    train_stats = make_stats()
    process_oem("train", train_stats, oem_train_remaining)
    process_deepglobe("train", train_stats, dg_train_remaining)
    summary["train"] = finish_stats(train_stats)
    print(json.dumps(summary["train"], indent=4))

    # VALIDATION: retain the official OEM val list and DeepGlobe valid split.
    print("\n" + "=" * 50)
    print("PROCESSING VAL")
    print("=" * 50)
    val_stats = make_stats()
    process_oem("val", val_stats)
    process_deepglobe("val", val_stats)
    summary["val"] = finish_stats(val_stats)
    print(json.dumps(summary["val"], indent=4))

    # TEST: only held-out source images from the original training partitions.
    print("\n" + "=" * 50)
    print("PROCESSING TEST (HELD-OUT TRAIN SOURCES)")
    print("=" * 50)
    test_stats = make_stats()
    process_oem("test", test_stats, oem_test_entries)
    process_deepglobe("test", test_stats, dg_test_files)
    summary["test"] = finish_stats(test_stats)
    print(json.dumps(summary["test"], indent=4))

    # Save the split details for reproducibility.
    split_details = {
        "method": "source-image-level holdout before patch extraction",
        "test_fraction": 0.10,
        "random_seed": 42,
        "oem_train_source_entries": len(oem_train_entries),
        "oem_train_entries_used_for_training": len(oem_train_remaining),
        "oem_train_entries_reserved_for_test": len(oem_test_entries),
        "deepglobe_train_source_images": len(dg_train_files),
        "deepglobe_train_images_used_for_training": len(dg_train_remaining),
        "deepglobe_train_images_reserved_for_test": len(dg_test_files),
        "note": "OEM entries with missing images/labels are reported and skipped. The original OEM test.txt is not used because its labels are unavailable."
    }
    (OUTPUT / "split_details.json").write_text(
        json.dumps(split_details, indent=4), encoding="utf-8"
    )

    summary_path = OUTPUT / "preparation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED")
    print("=" * 50)
    print(f"Output folder: {OUTPUT}")
    print(f"Summary file: {summary_path}")
    print("Next: verify train/val/test image and mask counts before training.")


if __name__ == "__main__":
    main()