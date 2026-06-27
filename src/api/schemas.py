"""
schemas.py
Pydantic models for request/response validation in the prediction API.
"""
from pydantic import BaseModel
from typing import Dict


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    all_probabilities: Dict[str, float]
    gradcam_available: bool = True


class HealthResponse(BaseModel):
    status: str
    model_architecture: str
    device: str
