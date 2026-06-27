"""
evaluate.py
Loads the best saved model and evaluates it on the held-out test set.
Produces: accuracy, precision, recall, F1, AUC-ROC, confusion matrix plot,
and a classification report saved to reports/.

Run: python -m src.training.evaluate
"""
import os
import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.dataset import get_dataloaders, load_config
from src.models.architecture import build_model


def evaluate_model(model, loader, device, num_classes):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_probs, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
    auc = roc_auc_score(y_true, y_probs[:, 1])

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return auc


def main():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, _ = get_dataloaders(config)

    checkpoint = torch.load(config["model"]["save_path"], map_location=device)
    model = build_model(
        architecture=checkpoint["architecture"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    class_names = config["data"]["class_names"]
    y_true, y_pred, y_probs = evaluate_model(model, test_loader, device, len(class_names))

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    os.makedirs(config["explainability"]["output_dir"], exist_ok=True)
    cm_path = os.path.join(config["explainability"]["output_dir"], "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)
    print(f"Confusion matrix saved to {cm_path}")

    if len(class_names) == 2:
        roc_path = os.path.join(config["explainability"]["output_dir"], "roc_curve.png")
        auc = plot_roc_curve(y_true, y_probs, roc_path)
        print(f"ROC curve saved to {roc_path} (AUC = {auc:.4f})")


if __name__ == "__main__":
    main()
