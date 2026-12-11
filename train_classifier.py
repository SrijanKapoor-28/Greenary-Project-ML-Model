
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from image_classifier import create_classifier

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "image_type_dataset"
MODEL_PATH = ROOT / "satellite_classifier.pth"

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.0001


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Using device:", device)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_data = datasets.ImageFolder(
        DATASET_DIR / "train",
        transform=train_transform,
    )
    valid_data = datasets.ImageFolder(
        DATASET_DIR / "valid",
        transform=valid_transform,
    )

    print("Class mapping:", train_data.class_to_idx)
    print("Training images:", len(train_data))
    print("Validation images:", len(valid_data))

    if train_data.class_to_idx != valid_data.class_to_idx:
        raise ValueError("Training and validation classes do not match.")

    if len(train_data) == 0 or len(valid_data) == 0:
        raise ValueError("Training or validation dataset is empty.")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = create_classifier(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )

    best_accuracy = -1.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_accuracy = 100 * correct / total
        train_loss = total_loss / total

        model.eval()
        valid_loss = 0.0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                valid_loss += loss.item() * images.size(0)
                valid_correct += (
                    outputs.argmax(1) == labels
                ).sum().item()
                valid_total += labels.size(0)

        valid_accuracy = 100 * valid_correct / valid_total
        valid_loss /= valid_total

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.2f}% | "
            f"Validation loss: {valid_loss:.4f} | "
            f"Validation accuracy: {valid_accuracy:.2f}%"
        )

        if valid_accuracy > best_accuracy:
            best_accuracy = valid_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_data.class_to_idx,
                "validation_accuracy": valid_accuracy,
            }, MODEL_PATH)

            print("Saved best model:", MODEL_PATH)

    print("\nTraining finished.")
    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
