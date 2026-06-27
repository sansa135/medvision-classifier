"""
test_model.py
Unit tests for model architecture and Grad-CAM target-layer mapping.
Run with: pytest tests/
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from src.models.architecture import build_model, get_target_layer, count_parameters


def test_resnet50_builds():
    model = build_model("resnet50", num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2)


def test_efficientnet_builds():
    model = build_model("efficientnet_b0", num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2)


def test_densenet_builds():
    model = build_model("densenet121", num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2)


def test_freeze_backbone():
    model = build_model("resnet50", num_classes=2, pretrained=False, freeze_backbone=True)
    info = count_parameters(model)
    assert info["frozen"] > 0
    assert info["trainable"] < info["total"]


def test_target_layer_resolves():
    model = build_model("resnet50", num_classes=2, pretrained=False)
    layer = get_target_layer(model, "resnet50")
    assert layer is not None


def test_invalid_architecture_raises():
    try:
        build_model("not_a_real_model", num_classes=2)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
