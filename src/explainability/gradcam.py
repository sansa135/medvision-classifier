"""
gradcam.py
Grad-CAM explainability: generates a heatmap overlay showing which regions
of an X-ray image most influenced the model's prediction.

This is critical for medical imaging — clinicians need to know *why* a model
flagged an image, not just the prediction itself.

Run standalone: python -m src.explainability.gradcam --image path/to/xray.png
"""
import os
import sys
import argparse
import yaml
import torch
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.models.architecture import build_model, get_target_layer
from src.data.dataset import get_transforms, load_config


class GradCAM:
    """
    Minimal, dependency-light Grad-CAM implementation.
    Hooks into the target conv layer's forward and backward pass to compute
    class activation maps.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        gradients = self.gradients[0]      # [C, H, W]
        activations = self.activations[0]   # [C, H, W]

        weights = gradients.mean(dim=(1, 2))  # Global average pool gradients -> [C]
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy(), class_idx, torch.softmax(output, dim=1)[0].detach().cpu().numpy()


def overlay_heatmap(original_image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlays the Grad-CAM heatmap on top of the original image."""
    img_np = np.array(original_image.resize((224, 224))).astype(np.uint8)

    heatmap = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap_color + (1 - alpha) * img_np).astype(np.uint8)
    return overlay


def run_gradcam_on_image(image_path: str, config: dict, save_path: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(config["model"]["save_path"], map_location=device)
    model = build_model(
        architecture=checkpoint["architecture"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    target_layer = get_target_layer(model, checkpoint["architecture"])
    gradcam = GradCAM(model, target_layer)

    original_image = Image.open(image_path).convert("RGB")
    transform = get_transforms(config["data"]["image_size"], train=False)
    input_tensor = transform(original_image).unsqueeze(0).to(device)

    cam, predicted_class, probs = gradcam.generate(input_tensor)
    overlay = overlay_heatmap(original_image, cam)

    class_names = config["data"]["class_names"]
    result = {
        "predicted_class": class_names[predicted_class],
        "confidence": float(probs[predicted_class]),
        "all_probabilities": {c: float(p) for c, p in zip(class_names, probs)},
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        Image.fromarray(overlay).save(save_path)
        result["heatmap_path"] = save_path

    return result, overlay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Grad-CAM heatmap for an X-ray image")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", default="reports/figures/gradcam_output.png")
    args = parser.parse_args()

    config = load_config()
    result, _ = run_gradcam_on_image(args.image, config, save_path=args.output)

    print(f"Prediction: {result['predicted_class']} (confidence: {result['confidence']:.2%})")
    print(f"All probabilities: {result['all_probabilities']}")
    print(f"Heatmap saved to: {result['heatmap_path']}")
