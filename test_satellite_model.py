from pathlib import Path

import torch
import numpy as np
from PIL import Image

from model import GreeneryModel


# Configuration
MODEL_PATH = Path("greenery_model.pth")
IMAGE_PATH = Path("satellite.jpg")
IMAGE_SIZE = (256, 256)


def test_satellite_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Satellite image not found: {IMAGE_PATH}"
        )

    # Load trained model
    model = GreeneryModel().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Load and preprocess satellite image
    image = Image.open(IMAGE_PATH).convert("RGB")
    print("Original image dimensions:", image.size)

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)

    # Run model
    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.sigmoid(logits)

    # Extract probability values
    probabilities = probabilities[0, 0].cpu().numpy()

    print("\n--- Model Diagnostics ---")
    print("Device:", device)
    print("Logit minimum:", logits.min().item())
    print("Logit maximum:", logits.max().item())
    print("Probability minimum:", probabilities.min())
    print("Probability maximum:", probabilities.max())
    print("Mean probability:", probabilities.mean())

    # Compare different thresholds
    print("\n--- Threshold Comparison ---")

    for threshold in [0.25, 0.35, 0.50, 0.65]:
        mask = probabilities >= threshold

        greenery_pixels = np.count_nonzero(mask)
        total_pixels = mask.size

        percentage = greenery_pixels / total_pixels * 100

        print(
            f"Threshold {threshold:.2f}: "
            f"{percentage:.2f}% predicted greenery"
        )

    # Save a diagnostic mask using threshold 0.25
    threshold = 0.25
    mask = probabilities >= threshold

    mask_image = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    mask_image.save("satellite_test_mask.png")

    print("\nDiagnostic mask saved as satellite_test_mask.png")


if __name__ == "__main__":
    test_satellite_model()
