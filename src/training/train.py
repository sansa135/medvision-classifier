"""
train.py
Full training loop: mixed precision, class-weighted loss, cosine LR schedule,
early stopping, and checkpointing of the best model by validation F1 score.

Run: python -m src.training.train
"""
import os
import sys
import time
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.dataset import get_dataloaders, compute_class_weights, load_config
from src.models.architecture import build_model, count_parameters


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc="train" if train else "val", leave=False):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            with autocast(enabled=scaler is not None):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    return avg_loss, acc, f1


def main():
    config = load_config()
    set_seed(config["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, _, train_ds = get_dataloaders(config)

    model_cfg = config["model"]
    model = build_model(
        architecture=model_cfg["architecture"],
        num_classes=model_cfg["num_classes"],
        pretrained=model_cfg["pretrained"],
        freeze_backbone=model_cfg["freeze_backbone"],
        dropout=model_cfg["dropout"],
    ).to(device)

    param_info = count_parameters(model)
    print(f"Model: {model_cfg['architecture']} | "
          f"Total params: {param_info['total']:,} | "
          f"Trainable: {param_info['trainable']:,}")

    train_cfg = config["training"]

    if train_cfg["class_weighting"]:
        weights = compute_class_weights(train_ds).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print(f"Using class weights: {weights.tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    scaler = GradScaler() if (train_cfg["mixed_precision"] and device.type == "cuda") else None

    os.makedirs(model_cfg["checkpoint_dir"], exist_ok=True)
    best_f1 = 0.0
    patience_counter = 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        start = time.time()

        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, train=True
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, train=False
        )

        scheduler.step()
        elapsed = time.time() - start

        print(f"Epoch {epoch:02d}/{train_cfg['epochs']} | "
              f"train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f} | "
              f"{elapsed:.1f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": model_cfg["architecture"],
                "num_classes": model_cfg["num_classes"],
                "val_f1": val_f1,
                "epoch": epoch,
            }, model_cfg["save_path"])
            print(f"  -> New best model saved (val_f1={val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= train_cfg["early_stopping_patience"]:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    print(f"Training complete. Best val F1: {best_f1:.4f}")
    print(f"Best model saved to: {model_cfg['save_path']}")


if __name__ == "__main__":
    main()
