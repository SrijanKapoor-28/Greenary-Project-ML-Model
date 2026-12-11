"""Compare greenery masks from two aligned satellite images using U-Net v3."""

import cv2
import numpy as np
from PIL import Image

from unet_predictor import predict_greenery


def read_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def align_images(old_image, new_image):
    old_gray = cv2.cvtColor(old_image, cv2.COLOR_RGB2GRAY)
    new_gray = cv2.cvtColor(new_image, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=3000)
    key_old, desc_old = orb.detectAndCompute(old_gray, None)
    key_new, desc_new = orb.detectAndCompute(new_gray, None)

    if desc_old is None or desc_new is None:
        raise ValueError("Not enough features to align these images.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(desc_old, desc_new, k=2)
    good_matches = [m for pair in matches if len(pair) == 2
                    for m, n in [pair] if m.distance < 0.75 * n.distance]

    if len(good_matches) < 10:
        raise ValueError(
            "Images could not be aligned reliably. "
            "Try images with more overlapping details."
        )

    old_points = np.float32([key_old[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    new_points = np.float32([key_new[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inliers = cv2.findHomography(
        new_points, old_points, cv2.RANSAC, 5.0
    )
    if homography is None or inliers is None:
        raise ValueError("Image alignment failed.")

    inlier_count = int(inliers.sum())
    if inlier_count < 10:
        raise ValueError("Image alignment is not reliable.")

    height, width = old_image.shape[:2]
    aligned_new = cv2.warpPerspective(new_image, homography, (width, height))
    source_mask = np.full(new_image.shape[:2], 255, dtype=np.uint8)
    valid_mask = cv2.warpPerspective(source_mask, homography, (width, height))
    alignment_quality = inlier_count / len(good_matches)

    return aligned_new, valid_mask, alignment_quality


def compare_satellite_images(old_path, new_path):
    old_image = read_image(old_path)
    new_image = read_image(new_path)

    aligned_new, valid_mask, quality = align_images(old_image, new_image)
    valid = valid_mask > 0
    if not np.any(valid):
        raise ValueError("No overlapping image area found.")

    old_green, _ = predict_greenery(old_image)
    new_green, _ = predict_greenery(aligned_new)

    old_percentage = float(old_green[valid].mean() * 100.0)
    new_percentage = float(new_green[valid].mean() * 100.0)
    difference = new_percentage - old_percentage

    old_binary = old_green.astype(bool)
    new_binary = new_green.astype(bool)
    vegetation_lost = old_binary & ~new_binary & valid
    vegetation_gained = ~old_binary & new_binary & valid

    overlay = aligned_new.copy()
    overlay[vegetation_lost] = (255, 0, 0)
    overlay[vegetation_gained] = (0, 255, 0)
    overlay[~valid] = old_image[~valid]

    Image.fromarray(overlay).save("comparison_result.png")
    Image.fromarray((old_green * 255).astype(np.uint8)).save("old_greenery_mask.png")
    Image.fromarray((new_green * 255).astype(np.uint8)).save("new_greenery_mask.png")

    return {
        "old_greenery": round(old_percentage, 2),
        "new_greenery": round(new_percentage, 2),
        "difference": round(difference, 2),
        "status": (
            "Greenery increased" if difference > 0
            else "Greenery decreased" if difference < 0
            else "No measured change"
        ),
        "vegetation_lost_pixels": int(vegetation_lost.sum()),
        "vegetation_gained_pixels": int(vegetation_gained.sum()),
        "alignment_quality": round(float(quality), 3),
        "comparison_image": "comparison_result.png",
    }
