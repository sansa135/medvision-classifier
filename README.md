<div align="center">

# 🩻 Medical X-ray Classifier

### Deep learning for chest X-ray disease detection — with built-in explainability

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/sansa135/medvision-classifier/ci.yml?style=flat-square&label=CI)](../../actions)
[![Last Commit](https://img.shields.io/github/last-commit/sansa135/medvision-classifier?style=flat-square)](../../commits/main)
[![Stars](https://img.shields.io/github/stars/sansa135/medvision-classifier?style=flat-square)](../../stargazers)

**🔗 [Quick Start](#-quick-start) · [Explainability](#-explainability-grad-cam) · [API Docs](#-api-usage) · [Tech Stack](#-tech-stack)**

</div>

---

## ⚠️ Disclaimer

> 🚨 **This is a research/educational project, NOT a certified medical device.**
> It must never be used for real clinical diagnosis. Always consult a licensed
> radiologist or physician for actual medical decisions.

---

## 📌 Overview

> A deep learning system that classifies chest X-rays (e.g. **Normal vs. Pneumonia**)
> using transfer learning — and shows you **exactly which pixels it looked at**
> via Grad-CAM heatmaps, so predictions are interpretable, not just black-box outputs.

| | |
|---|---|
| 🎯 **Task** | Binary / multi-class chest X-ray classification |
| 🧠 **Approach** | Transfer learning (ResNet50 / EfficientNet-B0 / DenseNet121) |
| 🔍 **Explainability** | Grad-CAM heatmap overlays — see *why*, not just *what* |
| 🌐 **Serving** | FastAPI + Docker — upload an image, get prediction + heatmap |
| 📊 **Dataset** | [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) *(or any class-per-folder image dataset)* |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[🩻 Raw X-rays] -->|dataset.py| B[🧹 Preprocessed + Augmented]
    B -->|train.py| C[🧠 Transfer-learned CNN]
    C -->|evaluate.py| D[📊 Metrics + ROC + Confusion Matrix]
    C -->|gradcam.py| E[🔥 Grad-CAM Heatmap]
    C -->|main.py| F[🌐 FastAPI Service]
    F -->|Dockerfile| G[🐳 Container]
    G -->|CI/CD| H[☁️ Deployed API]

    style A fill:#FAEEDA,stroke:#854F0B,color:#412402
    style B fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    style C fill:#EEEDFE,stroke:#534AB7,color:#26215C
    style D fill:#EAF3DE,stroke:#3B6D11,color:#173404
    style E fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
    style F fill:#E6F1FB,stroke:#185FA5,color:#042C53
    style G fill:#E6F1FB,stroke:#185FA5,color:#042C53
    style H fill:#EAF3DE,stroke:#3B6D11,color:#173404
```

---

## 🔥 Explainability (Grad-CAM)

Most "is this X-ray sick or healthy" demos give you a number and nothing else.
This project overlays a **heatmap on the original image**, so you can see which
lung regions drove the model's decision — exactly what a clinician would want to verify.

```
Original X-ray  +  Grad-CAM heatmap  =  Interpretable diagnosis
   🩻                  🔥🔥🔥                    ✅
```

Generate one yourself:
```bash
python -m src.explainability.gradcam --image data/sample_images/example.png
```

---

## 📁 Project Structure
```
medvision-classifier/
├── 📂 data/
│   ├── raw/                  # train/val/test, one folder per class
│   ├── processed/
│   └── sample_images/        # a few demo images for quick testing
├── 📓 notebooks/                # EDA & experimentation
├── 🧠 src/
│   ├── data/
│   │   └── dataset.py         # Dataset, DataLoader, augmentation
│   ├── models/
│   │   └── architecture.py     # ResNet50 / EfficientNet / DenseNet builder
│   ├── training/
│   │   ├── train.py            # mixed precision, early stopping, AdamW + cosine LR
│   │   └── evaluate.py         # metrics, confusion matrix, ROC-AUC
│   ├── explainability/
│   │   └── gradcam.py          # Grad-CAM heatmap generation
│   └── api/
│       ├── main.py              # FastAPI app
│       └── schemas.py
├── 💾 models/                   # saved checkpoints (.pt)
├── 📈 reports/figures/          # confusion matrix, ROC curve, heatmaps
├── 🧪 tests/                    # unit tests (pytest)
├── ⚙️ .github/workflows/        # CI/CD pipeline
├── 🐳 Dockerfile
├── 🐳 docker-compose.yml
├── 📦 requirements.txt
├── 🔧 config.yaml               # central config — architecture, hyperparams, paths
└── 📘 README.md
```

---

## ⚡ Quick Start

### 1️⃣ Clone & set up environment

```bash
git clone https://github.com/sansa135/medvision-classifier.git
cd medvision-classifier

python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2️⃣ Get the dataset

Download the [Kaggle Chest X-Ray Pneumonia dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
and arrange it like this (any class-per-folder dataset works):

```
data/raw/
├── train/{NORMAL, PNEUMONIA}/
├── val/{NORMAL, PNEUMONIA}/
└── test/{NORMAL, PNEUMONIA}/
```

### 3️⃣ Run the pipeline

| Step | Command | What it does |
|:---:|---|---|
| 🧠 | `python -m src.training.train` | Trains the model (transfer learning, mixed precision) |
| 📊 | `python -m src.training.evaluate` | Reports accuracy, F1, AUC-ROC + confusion matrix |
| 🔥 | `python -m src.explainability.gradcam --image <path>` | Generates a Grad-CAM heatmap for one image |

### 4️⃣ Serve it as an API

```bash
uvicorn src.api.main:app --reload
```
🌐 Visit **http://127.0.0.1:8000/docs** for interactive Swagger documentation.

### 5️⃣ Or run it fully containerized 🐳

```bash
docker build -t xray-classifier .
docker run -p 8000:8000 xray-classifier
```

---

## 🔌 API Usage

<div align="center">

| Endpoint | Method | Description |
|---|:---:|---|
| `/` | GET | Health & model info |
| `/health` | GET | Liveness check |
| `/predict` | POST | Upload image → JSON prediction |
| `/predict/explain` | POST | Upload image → PNG with Grad-CAM heatmap |

</div>

**Example request:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@data/sample_images/example.png"
```

**Example response:**
```json
{
  "predicted_class": "PNEUMONIA",
  "confidence": 0.94,
  "all_probabilities": {
    "NORMAL": 0.06,
    "PNEUMONIA": 0.94
  },
  "gradcam_available": true
}
```

**Get the heatmap directly:**
```bash
curl -X POST "http://127.0.0.1:8000/predict/explain" \
     -F "file=@data/sample_images/example.png" \
     --output heatmap.png
```

---

## 🧪 Model Details

| | |
|---|---|
| 🏛️ **Backbones supported** | ResNet50, EfficientNet-B0, DenseNet121 (all ImageNet pretrained) |
| ⚖️ **Class imbalance handling** | Inverse-frequency class weighting in the loss function |
| 🌀 **Augmentation** | Random flip, rotation, color jitter (train only) |
| ⚡ **Training speed-ups** | Mixed precision (AMP), cosine LR schedule, early stopping |
| 📐 **Evaluation metrics** | Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix |

Switch architectures with one line in `config.yaml`:
```yaml
model:
  architecture: "efficientnet_b0"   # or resnet50 / densenet121
```

---

## ✅ Testing

```bash
pytest tests/
```
Covers model construction for all 3 architectures, backbone freezing, and Grad-CAM output validity — all runnable on CPU with no dataset required.

## 🔁 CI/CD

GitHub Actions lints and tests on every push — see the badge at the top and `.github/workflows/ci.yml`.

---

## 🧰 Tech Stack

<div align="center">

| Layer | Tools |
|---|---|
| 🐍 **Language** | Python 3.11 |
| 🧠 **Deep Learning** | PyTorch, torchvision |
| 🖼️ **Image Processing** | Pillow, OpenCV, Albumentations |
| 🔥 **Explainability** | Custom Grad-CAM hooks |
| 🌐 **API** | FastAPI, uvicorn, Pydantic |
| 🐳 **Containerization** | Docker, docker-compose |
| 🔁 **CI/CD** | GitHub Actions |
| 🧪 **Testing** | pytest |

</div>

---

## 🗺️ Roadmap

- [ ] Add Grad-CAM++ and Score-CAM for comparison
- [ ] Multi-class extension (COVID-19, TB, lung opacity)
- [ ] Model calibration (temperature scaling) for trustworthy probabilities
- [ ] Experiment tracking with MLflow / Weights & Biases
- [ ] Deploy to cloud (Render, AWS SageMaker, GCP Vertex AI)

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

<div align="center">

⭐ **If this helped you, consider starring the repo!** ⭐

Made with 🐍 + 🧠 + ☕ by [@sansa135](https://github.com/sansa135)

</div>
