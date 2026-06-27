"""
dataset.py
PyTorch Dataset and DataLoader utilities for chest X-ray classification.

Expected directory layout:
    data/raw/
        train/
            NORMAL/
            PNEUMONIA/
        val/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/

This layout matches the popular Kaggle "Chest X-Ray Images (Pneumonia)" dataset,
but works for any binary/multi-class image classification folder structure.
"""
import os
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class ChestXrayDataset(Dataset):
    """Loads images from a class-per-folder directory structure."""

    def __init__(self, root_dir: str, class_names: list, transform=None):
        self.root_dir = root_dir
        self.class_names = class_names
        self.transform = transform
        self.samples = []

        for label_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(class_dir, fname), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_counts(self):
        """Returns count per class — used for class-weighted loss."""
        counts = [0] * len(self.class_names)
        for _, label in self.samples:
            counts[label] += 1
        return counts


def get_transforms(image_size: int, train: bool = True):
    """
    Returns torchvision transforms.
    Training transforms include augmentation; validation/test do not.
    Normalization uses ImageNet statistics since we use pretrained backbones.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])


def get_dataloaders(config: dict):
    """Builds train/val/test DataLoaders from config."""
    data_cfg = config["data"]
    root = data_cfg["raw_dir"]
    image_size = data_cfg["image_size"]
    class_names = data_cfg["class_names"]

    train_ds = ChestXrayDataset(
        os.path.join(root, "train"), class_names,
        transform=get_transforms(image_size, train=True)
    )
    val_ds = ChestXrayDataset(
        os.path.join(root, "val"), class_names,
        transform=get_transforms(image_size, train=False)
    )
    test_ds = ChestXrayDataset(
        os.path.join(root, "test"), class_names,
        transform=get_transforms(image_size, train=False)
    )

    train_loader = DataLoader(
        train_ds, batch_size=data_cfg["batch_size"], shuffle=True,
        num_workers=data_cfg["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=data_cfg["batch_size"], shuffle=False,
        num_workers=data_cfg["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=data_cfg["batch_size"], shuffle=False,
        num_workers=data_cfg["num_workers"], pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_ds


def compute_class_weights(train_ds: ChestXrayDataset) -> torch.Tensor:
    """Inverse-frequency class weights — important for imbalanced medical datasets."""
    counts = train_ds.get_class_counts()
    total = sum(counts)
    weights = [total / (len(counts) * c) if c > 0 else 0.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float32)
