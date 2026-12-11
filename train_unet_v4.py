
import os
import random
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "prepared_data"

V3_PATH = ROOT / "greenery_unet_v3.pth"
MODEL_PATH = ROOT / "greenery_unet_v4.pth"
HISTORY_PATH = ROOT / "training_history_v4.csv"

BATCH_SIZE = 2
EPOCHS = 15
LR = 0.0003
BASE_CHANNELS = 16

TRAIN_PER_SOURCE = 3000
VAL_PER_SOURCE = 750

THRESHOLD = 0.4
IGNORE = 255
PATIENCE = 5

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

ImageFile.LOAD_TRUNCATED_IMAGES = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(
    max(1, min(4, os.cpu_count() or 2))
)

# ---------------- DATASET ----------------

class GreeneryDataset(Dataset):

    def __init__(self, split, per_source, augment=False):

        self.augment = augment

        image_dir = DATA / split / "images"
        mask_dir = DATA / split / "masks"

        sources = {
            "oem": [],
            "deepglobe": []
        }

        for image_path in sorted(image_dir.glob("*.jpg")):

            name = image_path.name.lower()

            if name.startswith("oem_"):
                source = "oem"
            elif name.startswith("deepglobe_"):
                source = "deepglobe"
            else:
                continue

            mask_path = mask_dir / (
                image_path.stem + ".png"
            )

            if mask_path.exists():
                sources[source].append(
                    (image_path, mask_path)
                )

        self.samples = []
        rng = random.Random(42)

        for source, samples in sources.items():

            if not samples:
                raise RuntimeError(
                    f"No samples found for {source}"
                )

            count = min(per_source, len(samples))

            selected = rng.sample(
                samples, count
            )

            self.samples.extend(selected)

            print(
                f"{source}: selected {count}"
            )

        rng.shuffle(self.samples)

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

        mask = torch.where(
            mask == IGNORE,
            255,
            (mask > 0).long()
        )

        if self.augment:

            if random.random() < 0.5:
                image = torch.flip(image, [2])
                mask = torch.flip(mask, [1])

            if random.random() < 0.5:
                image = torch.flip(image, [1])
                mask = torch.flip(mask, [0])

            rotations = random.randint(0, 3)

            image = torch.rot90(
                image, rotations, [1, 2]
            )

            mask = torch.rot90(
                mask, rotations, [0, 1]
            )

            # Brightness
            if random.random() < 0.7:
                image = image * random.uniform(
                    0.85, 1.15
                )

            # Contrast
            if random.random() < 0.7:
                mean = image.mean(
                    dim=(1, 2), keepdim=True
                )

                image = (
                    (image - mean)
                    * random.uniform(0.85, 1.15)
                    + mean
                )

            # Saturation
            if random.random() < 0.5:

                gray = (
                    0.299 * image[0:1]
                    + 0.587 * image[1:2]
                    + 0.114 * image[2:3]
                )

                image = gray + random.uniform(
                    0.8, 1.2
                ) * (image - gray)

            image = image.clamp(0, 1)

        return image, mask.float()


# ---------------- U-NET ----------------

class DoubleConv(nn.Module):

    def __init__(self, inp, out):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                inp, out, 3, padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out, out, 3, padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self, base=16):

        super().__init__()

        c1 = base
        c2 = base * 2
        c3 = base * 4
        c4 = base * 8
        c5 = base * 16

        self.pool = nn.MaxPool2d(2)

        self.enc1 = DoubleConv(3, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)

        self.bottleneck = DoubleConv(c4, c5)

        self.up4 = nn.ConvTranspose2d(
            c5, c4, 2, stride=2
        )
        self.dec4 = DoubleConv(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(
            c4, c3, 2, stride=2
        )
        self.dec3 = DoubleConv(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(
            c3, c2, 2, stride=2
        )
        self.dec2 = DoubleConv(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(
            c2, c1, 2, stride=2
        )
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.output = nn.Conv2d(c1, 1, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], 1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], 1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], 1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], 1)
        )

        return self.output(d1)


# ---------------- BCE + TVERSKY LOSS ----------------

def greenery_loss(logits, targets):

    if targets.ndim == 3:
        targets = targets.unsqueeze(1)

    valid = (targets != IGNORE).float()

    clean = torch.where(
        valid > 0,
        targets,
        torch.zeros_like(targets)
    )

    bce_map = F.binary_cross_entropy_with_logits(
        logits,
        clean,
        reduction="none"
    )

    bce = (
        (bce_map * valid).sum()
        / valid.sum().clamp(min=1)
    )

    probs = torch.sigmoid(logits) * valid

    dims = (1, 2, 3)

    tp = (probs * clean).sum(dims)

    fp = (
        probs * (1 - clean) * valid
    ).sum(dims)

    fn = (
        (1 - probs) * clean
    ).sum(dims)

    alpha = 0.3
    beta = 0.7

    tversky = (
        (tp + 1e-6)
        / (
            tp + alpha * fp
            + beta * fn + 1e-6
        )
    )

    return (
        0.4 * bce
        + 0.6 * (1 - tversky.mean())
    )


# ---------------- METRICS ----------------

def metrics(tp, fp, fn, tn):

    eps = 1e-8

    return {
        "dice": 2 * tp / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn + eps)
    }


def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss = 0
    batches = 0

    tp = fp = fn = tn = 0

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            logits = model(images)

            loss = greenery_loss(
                logits, masks
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        total_loss += loss.item()
        batches += 1

        with torch.no_grad():

            target = masks.unsqueeze(1)
            valid = target != IGNORE

            actual = target >= 0.5

            predicted = (
                torch.sigmoid(logits) >= THRESHOLD
            )

            tp += int(
                (predicted & actual & valid).sum()
            )

            fp += int(
                (predicted & ~actual & valid).sum()
            )

            fn += int(
                (~predicted & actual & valid).sum()
            )

            tn += int(
                (~predicted & ~actual & valid).sum()
            )

    return (
        total_loss / max(batches, 1),
        metrics(tp, fp, fn, tn)
    )


# ---------------- MAIN TRAINING ----------------

def main():

    if not V3_PATH.exists():
        raise FileNotFoundError(V3_PATH)

    print("Device:", DEVICE)

    train_ds = GreeneryDataset(
        DATA / "train",
        TRAIN_PER_SOURCE,
        augment=True
    )

    val_ds = GreeneryDataset(
        DATA / "val",
        VAL_PER_SOURCE,
        augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = UNet(BASE_CHANNELS).to(DEVICE)

    try:
        checkpoint = torch.load(
            V3_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            V3_PATH,
            map_location=DEVICE
        )

    if checkpoint.get("base_channels", 16) != BASE_CHANNELS:
        raise ValueError(
            "V3 architecture does not match V4."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print("Loaded V3 checkpoint successfully.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    best_dice = -1
    no_improvement = 0
    history = []

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEPOCH {epoch}/{EPOCHS}")

        train_loss, train_metrics = run_epoch(
            model, train_loader, optimizer
        )

        val_loss, val_metrics = run_epoch(
            model, val_loader
        )

        scheduler.step(val_metrics["dice"])

        print(
            f"Train loss: {train_loss:.4f} | "
            f"Train Dice: {train_metrics['dice']:.4f}"
        )

        print(
            f"Val loss: {val_loss:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f}"
        )

        print(
            f"Precision: {val_metrics['precision']:.4f} | "
            f"Recall: {val_metrics['recall']:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_metrics["dice"],
            "val_loss": val_loss,
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_accuracy": val_metrics["accuracy"]
        })

        if val_metrics["dice"] > best_dice:

            best_dice = val_metrics["dice"]
            no_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "base_channels": BASE_CHANNELS,
                "image_size": 256,
                "threshold": THRESHOLD,
                "ignore_value": IGNORE,
                "best_val_dice": best_dice,
                "epoch": epoch,
                "initialized_from": "greenery_unet_v3.pth"
            }, MODEL_PATH)

            print("BEST V4 MODEL SAVED")

        else:
            no_improvement += 1
            print(
                f"No improvement: {no_improvement}/{PATIENCE}"
            )

        with open(
            HISTORY_PATH, "w", newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=history[0].keys()
            )

            writer.writeheader()
            writer.writerows(history)

        if no_improvement >= PATIENCE:
            print("Early stopping.")
            break

    print("\nV4 TRAINING COMPLETED")
    print("Best validation Dice:", best_dice)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
