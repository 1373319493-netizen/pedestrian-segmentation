from pathlib import Path
import argparse
import csv
import importlib
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet import SmallUNet

PedestrianDataset = importlib.import_module("04_dataset").PedestrianDataset
ROOT = Path(__file__).resolve().parent


def loss_function(logits, masks):
    # BCEWithLogitsLoss includes a numerically stable sigmoid calculation.
    bce = nn.functional.binary_cross_entropy_with_logits(logits, masks)
    probabilities = torch.sigmoid(logits)
    dims = (1, 2, 3)
    overlap = (probabilities * masks).sum(dims)
    soft_dice = (2 * overlap + 1) / (probabilities.sum(dims) + masks.sum(dims) + 1)
    return bce + (1 - soft_dice).mean()


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = dice_sum = count = 0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            # Threshold only for evaluation, never for the training loss.
            predictions = (torch.sigmoid(logits.detach()) >= 0.5).float()
            dims = (1, 2, 3)
            dice = (2 * (predictions * masks).sum(dims) + 1e-7) / (
                predictions.sum(dims) + masks.sum(dims) + 1e-7
            )
            n = images.shape[0]
            loss_sum += loss.item() * n
            dice_sum += dice.sum().item()
            count += n
    return loss_sum / count, dice_sum / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = PedestrianDataset(ROOT, "train", augment=True)
    val_data = PedestrianDataset(ROOT, "val", augment=False)
    train_loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=8, shuffle=False, num_workers=0)
    model = SmallUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    results = ROOT / "results"
    checkpoints = ROOT / "checkpoints"
    results.mkdir(exist_ok=True)
    checkpoints.mkdir(exist_ok=True)
    history = []
    best_loss = float("inf")
    print(f"Device: {device} | Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Train: {len(train_data)} | Validation: {len(val_data)} | Test set unused", flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, _ = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_dice = run_epoch(model, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_dice=val_dice, lr=lr)
        history.append(row)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(dict(model_state=model.state_dict(), epoch=epoch,
                            val_loss=val_loss, val_dice=val_dice,
                            image_size=96, seed=42), checkpoints / "best_unet.pt")
        with (results / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(f"Epoch {epoch:02d}/{args.epochs} | train={train_loss:.4f} | val={val_loss:.4f} | Dice={val_dice:.4f} | {time.time()-start:.1f}s", flush=True)
        scheduler.step()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation")
    axes[0].set_title("BCE + soft Dice loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["val_dice"] for r in history])
    axes[1].set_title("Validation Dice (threshold 0.5)")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(results / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Finished. Best validation loss: {best_loss:.4f}", flush=True)
    print(f"Saved model: {checkpoints / 'best_unet.pt'}", flush=True)


if __name__ == "__main__":
    main()
