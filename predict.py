from pathlib import Path

import torch
import numpy as np
from PIL import Image

from model import GreeneryModel


# Configuration
MODEL_PATH = Path("greenery_model.pth")
IMAGE_PATH = Path("satellite.jpg")
OUTPUT_MASK_PATH = Path("predicted_mask.png")

IMAGE_SIZE = (256, 256)

# Experimental threshold; validate before trusting predictions
THRESHOLD = 0.25


def predict_greenery(image_path):
    # Select CPU or GPU automatically
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not Path(image_path).exists():
        raise FileNotFoundError(
            f"Image file not found: {image_path}"
        )

    # Load the trained model
    model = GreeneryModel().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Open image and preserve original dimensions for reference
    original_image = Image.open(image_path).convert("RGB")
    original_size = original_image.size

    # Resize image to match the training input size
    resized_image = original_image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    # Convert image to a PyTorch tensor: [3, 256, 256]
    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)

    # Predict without calculating gradients
    with torch.no_grad():
        logits = model(image_tensor)

        # Convert scores into probabilities between 0 and 1
        probabilities = torch.sigmoid(logits)

        # Convert probabilities into a binary vegetation mask
        predicted_mask = (
            probabilities[0, 0] >= THRESHOLD
        ).cpu().numpy()

    # Calculate predicted greenery percentage
    greenery_pixels = np.count_nonzero(predicted_mask)
    total_pixels = predicted_mask.size

    greenery_percentage = (
        greenery_pixels / total_pixels
    ) * 100

    # Save the mask: white = predicted vegetation,
    # black = predicted non-vegetation
    mask_image = Image.fromarray(
        (predicted_mask * 255).astype(np.uint8)
    )
    mask_image.save(OUTPUT_MASK_PATH)

    print("Image:", image_path)
    print("Original image size:", original_size)
    print("Prediction size:", IMAGE_SIZE)
    print(f"Threshold: {THRESHOLD}")
    print(f"Predicted greenery: {greenery_percentage:.2f}%")
    print("Saved mask:", OUTPUT_MASK_PATH)

    return greenery_percentage


if __name__ == "__main__":
    predict_greenery(IMAGE_PATH)
