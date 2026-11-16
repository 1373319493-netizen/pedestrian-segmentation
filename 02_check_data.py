from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "PennFudanPed"

print(DATA_DIR)
print(DATA_DIR.exists())

IMAGE_DIR = DATA_DIR / "PNGImages"

image_paths = sorted(IMAGE_DIR.glob("*.png"))

print("images number：", len(image_paths))

image_path = image_paths[0]

with Image.open(image_path) as source:
    image = np.array(source.convert("RGB"))

mask_path = (
    DATA_DIR / "PedMasks"
    / f"{image_path.stem}_mask.png"
)

with Image.open(mask_path) as source:
    mask = np.array(source)

binary_mask = (mask >= 1).astype(np.uint8)

mask_3d = binary_mask[:, :, None]
foreground = image * mask_3d

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Original image")
axes[0].axis("off")

axes[1].imshow(binary_mask, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Binary mask")
axes[1].axis("off")

axes[2].imshow(foreground)
axes[2].set_title("Image x mask")
axes[2].axis("off")

fig.tight_layout()

output_path = ROOT / "results" / "data_preview.png"
output_path.parent.mkdir(exist_ok=True)

fig.savefig(output_path, dpi=150)
plt.close(fig)

os.startfile(output_path)

