
from pathlib import Path
import csv

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "prepared_data"

MODEL_PATH = ROOT / "greenery_unet_v4.pth"

BATCH_SIZE = 2
DEVICE = torch.device("cpu")
IGNORE_VALUE = 255

THRESHOLDS = [
    0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60
]

OUTPUT_CSV = ROOT / "evaluation_results_v4.csv"

torch.set_num_threads(4)


# ================= DATASET =================

class GreeneryDataset(Dataset):

    def __init__(self, split):

        self.image_dir = DATA_DIR / split / "images"
        self.mask_dir = DATA_DIR / split / "masks"

        self.samples = []

        for image_path in sorted(self.image_dir.glob("*")):

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png"
            ]:
                continue

            mask_path = self.mask_dir / (
                image_path.stem + ".png"
            )

            if mask_path.exists():
                self.samples.append(
                    (image_path, mask_path)
                )

        if not self.samples:
            raise RuntimeError(
                f"No image-mask pairs found for {split}"
            )

        print(
            f"{split}: {len(self.samples):,} samples"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as im:
            image = np.asarray(
                im.convert("RGB"),
                dtype=np.float32
            ) / 255.0

        with Image.open(mask_path) as im:
            mask = np.asarray(
                im.convert("L"),
                dtype=np.uint8
            )

        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        mask = torch.from_numpy(
            mask.copy()
        ).long()

        return image, mask


# ================= U-NET =================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self, base_channels=16):

        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c1 * 4
        c4 = c1 * 8
        c5 = c1 * 16

        self.pool = nn.MaxPool2d(2)

        self.enc1 = DoubleConv(3, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)

        self.bottleneck = DoubleConv(c4, c5)

        self.up4 = nn.ConvTranspose2d(c5, c4, 2, 2)
        self.dec4 = DoubleConv(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, 2, 2)
        self.dec3 = DoubleConv(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, 2)
        self.dec2 = DoubleConv(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, 2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.output = nn.Conv2d(c1, 1, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.output(d1)


# ================= METRICS =================

def new_counts():

    return {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0
    }


def update_counts(counts, predictions, targets):

    valid = targets != IGNORE_VALUE
    actual = targets == 1

    counts["tp"] += int(
        (predictions & actual & valid).sum().item()
    )

    counts["fp"] += int(
        (predictions & ~actual & valid).sum().item()
    )

    counts["fn"] += int(
        (~predictions & actual & valid).sum().item()
    )

    counts["tn"] += int(
        (~predictions & ~actual & valid).sum().item()
    )


def get_metrics(counts):

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    eps = 1e-8

    return {
        "dice": 2 * tp / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "accuracy": (tp + tn) / (
            tp + fp + fn + tn + eps
        )
    }


# ================= EVALUATION =================

@torch.no_grad()
def evaluate(model, loader, thresholds):

    model.eval()

    counts = {
        threshold: new_counts()
        for threshold in thresholds
    }

    total_batches = len(loader)

    for batch_number, (images, masks) in enumerate(loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(images)

        probabilities = torch.sigmoid(
            logits
        ).squeeze(1)

        for threshold in thresholds:

            predictions = probabilities >= threshold

            update_counts(
                counts[threshold],
                predictions,
                masks
            )

        if (batch_number + 1) % 500 == 0:

            print(
                f"  Evaluated {batch_number + 1}/"
                f"{total_batches} batches"
            )

    return {
        threshold: get_metrics(counts[threshold])
        for threshold in thresholds
    }


# ================= SAVE RESULTS =================

def save_results(val_results, best_threshold, test_metrics):

    with open(OUTPUT_CSV, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Dataset",
            "Threshold",
            "Dice",
            "IoU",
            "Precision",
            "Recall",
            "Accuracy"
        ])

        for threshold, metrics in val_results.items():

            writer.writerow([
                "Validation",
                threshold,
                *metrics.values()
            ])

        writer.writerow([
            "Test",
            best_threshold,
            *test_metrics.values()
        ])

    print("\nResults saved to:", OUTPUT_CSV)


# ================= MAIN =================

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("\nLoading V4 checkpoint...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = UNet(
        base_channels=checkpoint["base_channels"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("V4 checkpoint loaded successfully.")
    print("Best training epoch:", checkpoint["epoch"])
    print("Training validation Dice:", checkpoint["best_val_dice"])
    print("Device:", DEVICE)

    # ------------------------------------------
    # VALIDATION: Select threshold
    # ------------------------------------------

    val_dataset = GreeneryDataset("val")

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nEvaluating complete validation dataset...")

    val_results = evaluate(
        model,
        val_loader,
        THRESHOLDS
    )

    print("\n========== V4 VALIDATION RESULTS ==========")

    for threshold, metrics in val_results.items():

        print(f"\nThreshold: {threshold}")

        for name, value in metrics.items():
            print(f"{name.capitalize():12}: {value:.4f}")

    best_threshold = max(
        val_results,
        key=lambda t: val_results[t]["dice"]
    )

    print("\nBest V4 validation threshold:", best_threshold)

    # ------------------------------------------
    # TEST: Evaluate once using selected threshold
    # ------------------------------------------

    test_dataset = GreeneryDataset("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nEvaluating test dataset once...")

    test_results = evaluate(
        model,
        test_loader,
        [best_threshold]
    )

    test_metrics = test_results[best_threshold]

    print("\n========== V4 FINAL TEST RESULTS ==========")

    print("Selected threshold:", best_threshold)

    for name, value in test_metrics.items():
        print(f"{name.capitalize():12}: {value:.4f}")

    save_results(
        val_results,
        best_threshold,
        test_metrics
    )

    print("\nV4 evaluation completed.")


if __name__ == "__main__":
    main()
