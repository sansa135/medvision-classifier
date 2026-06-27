"""
main.py
FastAPI application serving:
  - /predict          -> classification result (JSON)
  - /predict/explain   -> classification result + Grad-CAM heatmap image

Accepts an uploaded X-ray image file (multipart/form-data).
"""
import io
import os
import sys
import yaml
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.models.architecture import build_model, get_target_layer
from src.data.dataset import get_transforms
from src.explainability.gradcam import GradCAM, overlay_heatmap
from src.api.schemas import PredictionResponse, HealthResponse

app = FastAPI(
    title="Medical X-ray Classification API",
    description=(
        "Serves a deep learning model for chest X-ray classification, "
        "with Grad-CAM explainability for clinical interpretability. "
        "This is a research/educational tool and is NOT a certified "
        "medical device — do not use for actual diagnosis."
    ),
    version="1.0.0",
)

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(config["model"]["save_path"], map_location=device)

model = build_model(
    architecture=checkpoint["architecture"],
    num_classes=checkpoint["num_classes"],
    pretrained=False,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

target_layer = get_target_layer(model, checkpoint["architecture"])
gradcam = GradCAM(model, target_layer)

class_names = config["data"]["class_names"]
transform = get_transforms(config["data"]["image_size"], train=False)


def validate_image(file: UploadFile):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="Only JPEG/PNG images are supported")


@app.get("/", response_model=HealthResponse)
def root():
    return HealthResponse(
        status="API is running",
        model_architecture=checkpoint["architecture"],
        device=str(device),
    )


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    validate_image(file)
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            predicted_idx = int(torch.argmax(probs).item())

        return PredictionResponse(
            predicted_class=class_names[predicted_idx],
            confidence=float(probs[predicted_idx]),
            all_probabilities={c: float(p) for c, p in zip(class_names, probs)},
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/explain")
async def predict_with_explanation(file: UploadFile = File(...)):
    """Returns a PNG image: the original X-ray with a Grad-CAM heatmap overlay."""
    validate_image(file)
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        cam, predicted_idx, probs = gradcam.generate(input_tensor)
        overlay = overlay_heatmap(image, cam)

        overlay_img = Image.fromarray(overlay)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        buf.seek(0)

        headers = {
            "X-Predicted-Class": class_names[predicted_idx],
            "X-Confidence": f"{float(probs[predicted_idx]):.4f}",
        }
        return StreamingResponse(buf, media_type="image/png", headers=headers)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
