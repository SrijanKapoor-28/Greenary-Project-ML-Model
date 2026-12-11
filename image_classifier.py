
import torch
import torch.nn as nn
from torchvision import models


def create_classifier(pretrained=True):
    weights = (
        models.ResNet18_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.resnet18(weights=weights)

    # Freeze most of the pretrained model
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Allow the last layer block to learn
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Replace the final layer with 2 output classes
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, 2)

    return model
