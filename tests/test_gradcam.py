"""
test_gradcam.py
Unit tests for the Grad-CAM explainability module.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
from src.models.architecture import build_model, get_target_layer
from src.explainability.gradcam import GradCAM


def test_gradcam_output_shape():
    model = build_model("resnet50", num_classes=2, pretrained=False)
    target_layer = get_target_layer(model, "resnet50")
    gradcam = GradCAM(model, target_layer)

    input_tensor = torch.randn(1, 3, 224, 224, requires_grad=True)
    cam, class_idx, probs = gradcam.generate(input_tensor)

    assert isinstance(cam, np.ndarray)
    assert cam.min() >= 0.0
    assert cam.max() <= 1.0 + 1e-5
    assert class_idx in (0, 1)
    assert len(probs) == 2
