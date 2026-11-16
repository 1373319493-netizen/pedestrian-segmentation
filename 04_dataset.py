from pathlib import Path
import json
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

class PedestrianDataset(Dataset):
    def __init__(self, root, split="train", augment=False):
        self.root = Path(root)
        self.augment = augment
        split_path = self.root / "data" / "splits.json"

        with open(split_path, "r", encoding="utf-8") as file:
            splits = json.load(file)

        self.image_names = splits[split]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]

        data_dir = self.root / "data" / "PennFudanPed"

        image_path = data_dir / "PNGImages" / image_name

        mask_name = Path(image_name).stem + "_mask.png"
        mask_path = data_dir / "PedMasks" / mask_name

        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image = image.resize(
                (96, 96),
                resample=Image.Resampling.BILINEAR
            )
            image = np.array(image)

        with Image.open(mask_path) as source:
            mask = source.resize(
                (96, 96),
                resample=Image.Resampling.NEAREST
            )
            mask = np.array(mask)

        if self.augment and random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        binary_mask = (mask >= 1).astype(np.float32)

        image = image.astype(np.float32) / 255.0

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(binary_mask).unsqueeze(0)

        return image, mask

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent

    dataset = PedestrianDataset(
        ROOT,
        split="train",
        augment=True
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    original_dataset = PedestrianDataset(
        ROOT, split="train", augment=False
    )

    augmented_dataset = PedestrianDataset(
        ROOT, split="train", augment=True
    )

    original_image, original_mask = original_dataset[0]

    random.seed(1)
    augmented_image, augmented_mask = augmented_dataset[0]

    original_rgb = original_image.permute(1, 2, 0).numpy()
    augmented_rgb = augmented_image.permute(1, 2, 0).numpy()

    original_label = original_mask.squeeze(0).numpy()
    augmented_label = augmented_mask.squeeze(0).numpy()

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))

    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title("Before: image")

    axes[0, 1].imshow(
        original_label, cmap="gray", vmin=0, vmax=1
    )
    axes[0, 1].set_title("Before: mask")

    axes[1, 0].imshow(augmented_rgb)
    axes[1, 0].set_title("After: flipped image")

    axes[1, 1].imshow(
        augmented_label, cmap="gray", vmin=0, vmax=1
    )
    axes[1, 1].set_title("After: flipped mask")

    for ax in axes.flat:
        ax.axis("off")

    fig.tight_layout()

    output_path = ROOT / "results" / "augmentation_preview.png"
    output_path.parent.mkdir(exist_ok=True)

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    os.startfile(output_path)
