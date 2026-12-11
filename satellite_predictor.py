
from pathlib import Path

import torch
from torchvision import transforms

from image_classifier import create_classifier

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "satellite_classifier.pth"

device = torch.device("cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
)

model = create_classifier(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

idx_to_class = {
    index: name
    for name, index in checkpoint["class_to_idx"].items()
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def predict_satellite(image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    predicted_index = probabilities.argmax().item()

    return {
        "label": idx_to_class[predicted_index],
        "confidence": float(probabilities[predicted_index]),
    }
