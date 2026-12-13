"""
Training pipeline for U-Net Brain MRI Tumor Segmentation.
Supports BraTS dataset directory structures, combined BCE + Dice loss,
learning rate scheduling, and checkpoint serialization.
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from ml.unet import UNet
from ml.evaluation import dice_coefficient
from utils.image_utils import generate_sample_mri_slice


class DiceLoss(nn.Module):
    """Soft Dice Loss for backpropagation during training."""
    def __init__(self, smooth: float = 1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice


class CombinedBCEDiceLoss(nn.Module):
    """Weighted sum of Binary Cross-Entropy and Soft Dice Loss."""
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1e-6):
        super(CombinedBCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.bce_weight * loss_bce + (1.0 - self.bce_weight) * loss_dice


class BrainMRIDataset(Dataset):
    """
    Dataset loader for 2D Brain MRI slices and corresponding tumor masks.
    Expects paired files (e.g. image_001.npy and mask_001.npy, or image directories).
    """
    def __init__(self, images_dir: str, masks_dir: str, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        
        if os.path.exists(images_dir):
            self.file_names = [f for f in sorted(os.listdir(images_dir)) if f.endswith(('.npy', '.png', '.jpg'))]
        else:
            self.file_names = []

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]
        img_path = os.path.join(self.images_dir, file_name)
        mask_path = os.path.join(self.masks_dir, file_name)
        
        if file_name.endswith('.npy'):
            image = np.load(img_path).astype(np.float32)
            mask = np.load(mask_path).astype(np.float32)
        else:
            import cv2
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # Ensure (1, H, W)
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=0)

        return torch.from_numpy(image).float(), torch.from_numpy(mask).float()


def generate_synthetic_training_dataset(data_dir: str = "dataset", count: int = 10):
    """Creates a small set of synthetic MRI slices and masks for training pipeline validation."""
    train_img_dir = os.path.join(data_dir, "train", "images")
    train_mask_dir = os.path.join(data_dir, "train", "masks")
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_mask_dir, exist_ok=True)
    
    for i in range(1, count + 1):
        img_p = os.path.join(train_img_dir, f"patient_{i:03d}_slice.npy")
        mask_p = os.path.join(train_mask_dir, f"patient_{i:03d}_slice.npy")
        if not os.path.exists(img_p) or not os.path.exists(mask_p):
            img, mask = generate_sample_mri_slice(256)
            np.save(img_p, img)
            np.save(mask_p, mask)


def train_model(
    data_dir: str = "dataset",
    output_dir: str = "models",
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    auto_generate_synthetic_if_empty: bool = False
):
    """
    Executes model training and saves checkpoints to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    weights_path = os.path.join(output_dir, "unet_brain_mri.pth")
    
    train_img_dir = os.path.join(data_dir, "train", "images")
    train_mask_dir = os.path.join(data_dir, "train", "masks")
    
    if not os.path.exists(train_img_dir) or len(os.listdir(train_img_dir)) == 0:
        if auto_generate_synthetic_if_empty:
            print("[INFO] Generating synthetic training samples for pipeline testing...")
            generate_synthetic_training_dataset(data_dir, count=8)
        else:
            print(f"[INFO] No training dataset found at '{train_img_dir}'.")
            print("[INFO] Please download the BraTS dataset or prepare training images in dataset/train/.")
            return None

    dataset = BrainMRIDataset(train_img_dir, train_mask_dir)
    if len(dataset) == 0:
        return None

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = CombinedBCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"Starting U-Net Training on device: {device} | Epochs: {epochs} | Batch Size: {batch_size}")
    history = {"train_loss": [], "val_dice": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, (imgs, masks) in enumerate(loader):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(loader)
        history["train_loss"].append(round(avg_loss, 4))
        print(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

    torch.save({"model_state_dict": model.state_dict(), "history": history}, weights_path)
    print(f"Model saved successfully to {weights_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net on Brain MRI Tumor Dataset")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic samples if dataset empty")
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        auto_generate_synthetic_if_empty=args.synthetic
    )
