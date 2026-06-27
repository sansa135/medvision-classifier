"""
architecture.py
Builds the classification model using transfer learning from pretrained
ImageNet backbones (ResNet50, EfficientNet-B0, DenseNet121).

Transfer learning is used because medical imaging datasets are typically
too small to train deep CNNs from scratch without severe overfitting.
"""
import torch
import torch.nn as nn
from torchvision import models


def build_model(architecture: str, num_classes: int, pretrained: bool = True,
                 freeze_backbone: bool = False, dropout: float = 0.3) -> nn.Module:
    """
    Returns a model with a custom classification head on top of a
    pretrained backbone.
    """
    if architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        backbone_params = [p for n, p in model.named_parameters() if "fc" not in n]

    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        backbone_params = [p for n, p in model.named_parameters() if "classifier" not in n]

    elif architecture == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        backbone_params = [p for n, p in model.named_parameters() if "classifier" not in n]

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    if freeze_backbone:
        for p in backbone_params:
            p.requires_grad = False

    return model


def get_target_layer(model: nn.Module, architecture: str):
    """
    Returns the convolutional layer to hook for Grad-CAM, per architecture.
    Grad-CAM needs the last conv layer before global pooling.
    """
    if architecture == "resnet50":
        return model.layer4[-1]
    elif architecture == "efficientnet_b0":
        return model.features[-1]
    elif architecture == "densenet121":
        return model.features[-1]
    else:
        raise ValueError(f"No target layer mapping for: {architecture}")


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
