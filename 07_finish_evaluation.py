from pathlib import Path
import base64
import csv
import html
import importlib
import json

import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet import SmallUNet

ROOT = Path(__file__).resolve().parent
Dataset = importlib.import_module("04_dataset").PedestrianDataset


def figure(panels, titles, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.8))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, **({"cmap": "gray", "vmin": 0, "vmax": 1} if panel.ndim == 2 else {}))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    model = SmallUNet()
    checkpoint = torch.load(ROOT / "checkpoints/best_unet.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    out = ROOT / "results/train_predictions"
    out.mkdir(exist_ok=True)
    dataset = Dataset(ROOT, "train", augment=False)
    rows = []
    with torch.no_grad():
        for i in range(len(dataset)):
            image, mask = dataset[i]
            probability = torch.sigmoid(model(image.unsqueeze(0)))[0]
            pred = (probability >= .5).float()
            dice = ((2 * (pred * mask).sum() + 1e-7) / (pred.sum() + mask.sum() + 1e-7)).item()
            rows.append({"filename": dataset.image_names[i], "dice": dice})
            if i < 3:
                rgb = image.permute(1, 2, 0).numpy()
                p = pred[0].numpy()
                figure([rgb, mask[0].numpy(), p, rgb * p[:, :, None]],
                       ["Input", "Ground truth", f"Prediction: Dice={dice:.3f}", "Image x prediction"],
                       out / f"{Path(dataset.image_names[i]).stem}.png")
    train_mean = sum(r["dice"] for r in rows) / len(rows)
    with (out / "dice_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "dice"])
        writer.writeheader()
        writer.writerows(rows)

    external = ROOT / "data/external/zidane.jpg"
    with Image.open(external) as source:
        rgb = np.asarray(source.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        prob = torch.sigmoid(model(image))[0, 0].numpy()
    pred = (prob >= .5).astype(np.float32)
    figure([rgb, prob, pred, rgb * pred[:, :, None]],
           ["External input", "Probability", "Prediction", "Image x prediction"],
           ROOT / "results/external_prediction.png")
    summary = {"train_mean_dice": train_mean, "train_samples": len(rows),
               "external_source": "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg",
               "external_foreground_fraction": float(pred.mean()),
               "external_dice": None}
    (ROOT / "results/additional_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
