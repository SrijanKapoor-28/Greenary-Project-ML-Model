"""U-Net v4 inference for satellite greenery segmentation.

The V4 model was trained on RGB images scaled to [0, 1] without ImageNet
normalization. Inference uses 256x256 tiles with overlap and weighted blending.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "greenery_unet_v4.pth"
IMAGE_SIZE = 256
DEFAULT_THRESHOLD = 0.50  # Selected using the complete V4 validation evaluation.
DEVICE = torch.device("cpu")

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(3, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)
        self.output = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


def _load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"U-Net V4 checkpoint not found: {MODEL_PATH}. "
            "Place greenery_unet_v4.pth beside app.py."
        )

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if "model_state_dict" not in checkpoint:
        raise KeyError("The U-Net V4 checkpoint has no 'model_state_dict'.")

    base_channels = int(checkpoint.get("base_channels", 16))
    model = UNet(base_channels=base_channels).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\nU-Net V4 loaded:", MODEL_PATH)
    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Best validation Dice:", checkpoint.get("best_val_dice", "unknown"))
    print("Inference threshold:", DEFAULT_THRESHOLD)
    print("Device:", DEVICE)
    return model


# Load once when this module is imported, not for every uploaded image.
unet_model = _load_model()


def _tile_starts(length, tile_size=IMAGE_SIZE, stride=192):
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _to_rgb_array(image):
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        array = np.asarray(image, dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (height, width, 3).")
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)

    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("The image has invalid dimensions.")

    return np.ascontiguousarray(array)


def predict_greenery(image, threshold=DEFAULT_THRESHOLD):
    """Return (binary_mask, greenery_percentage) for a PIL or RGB NumPy image.

    binary_mask is uint8 with 1=greenery and 0=other. The returned mask has
    exactly the input image's height and width.
    """
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    rgb = _to_rgb_array(image)
    height, width = rgb.shape[:2]

    # Reflect-pad only when the complete image is smaller than one model tile.
    padded_h = max(height, IMAGE_SIZE)
    padded_w = max(width, IMAGE_SIZE)

    if padded_h != height or padded_w != width:
        pad_h = padded_h - height
        pad_w = padded_w - width
        rgb_padded = np.pad(
            rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect"
        )
    else:
        rgb_padded = rgb

    # A clamped Hann window reduces the influence of tile-edge predictions.
    one_d = np.hanning(IMAGE_SIZE).astype(np.float32)
    one_d = np.maximum(one_d, 0.05)
    blend_weights = np.outer(one_d, one_d).astype(np.float32)

    probability_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight_sum = np.zeros((padded_h, padded_w), dtype=np.float32)

    y_starts = _tile_starts(padded_h)
    x_starts = _tile_starts(padded_w)

    with torch.inference_mode():
        for y in y_starts:
            for x in x_starts:
                tile = rgb_padded[y:y + IMAGE_SIZE, x:x + IMAGE_SIZE]
                tile_float = tile.astype(np.float32) / 255.0
                tensor = torch.from_numpy(tile_float.transpose(2, 0, 1).copy())
                tensor = tensor.unsqueeze(0).to(DEVICE)

                logits = unet_model(tensor)
                probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

                probability_sum[y:y + IMAGE_SIZE, x:x + IMAGE_SIZE] += (
                    probabilities * blend_weights
                )
                weight_sum[y:y + IMAGE_SIZE, x:x + IMAGE_SIZE] += blend_weights

    probability_map = probability_sum / np.maximum(weight_sum, 1e-8)
    probability_map = probability_map[:height, :width]
    mask = (probability_map >= float(threshold)).astype(np.uint8)
    percentage = float(mask.mean() * 100.0)

    print("\n--- U-Net V4 Diagnostics ---")
    print("Image dimensions:", (width, height))
    print("Tiles processed:", len(y_starts) * len(x_starts))
    print("Threshold:", threshold)
    print(f"Greenery estimate: {percentage:.2f}%")

    return mask, round(percentage, 2)
