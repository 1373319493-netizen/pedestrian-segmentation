from pathlib import Path
import csv
import importlib
import json

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet import SmallUNet

PedestrianDataset = importlib.import_module("04_dataset").PedestrianDataset
ROOT = Path(__file__).resolve().parent
SPLIT = "test"  # Evaluate the held-out test set with the selected checkpoint.


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet().to(device)
    checkpoint = torch.load(ROOT / "checkpoints" / "best_unet.pt",
                            map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dataset = PedestrianDataset(ROOT, split=SPLIT, augment=False)
    output_dir = ROOT / "results" / f"{SPLIT}_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    with torch.no_grad():
        for index in range(len(dataset)):
            image, mask = dataset[index]
            logits = model(image.unsqueeze(0).to(device))
            probability = torch.sigmoid(logits)[0].cpu()
            prediction = (probability >= 0.5).float()
            intersection = (prediction * mask).sum()
            dice = ((2 * intersection + 1e-7) /
                    (prediction.sum() + mask.sum() + 1e-7)).item()
            name = dataset.image_names[index]
            rows.append({"filename": name, "dice": dice})
            print(f"{index + 1:02d}/{len(dataset)} | {name} | Dice={dice:.4f}", flush=True)

            rgb = image.permute(1, 2, 0).numpy()
            true_mask = mask.squeeze(0).numpy()
            prob = probability.squeeze(0).numpy()
            pred = prediction.squeeze(0).numpy()
            panels = [rgb, true_mask, prob, pred, rgb * pred[:, :, None]]
            titles = ["Input", "Ground truth", "Probability",
                      f"Prediction: Dice={dice:.3f}", "Image x prediction"]
            fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
            for ax, panel, title in zip(axes, panels, titles):
                if panel.ndim == 2:
                    ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
                else:
                    ax.imshow(panel)
                ax.set_title(title)
                ax.axis("off")
            fig.suptitle(name)
            fig.tight_layout()
            fig.savefig(output_dir / f"{Path(name).stem}.png", dpi=120)
            plt.close(fig)

    average_dice = sum(row["dice"] for row in rows) / len(rows)
    with (output_dir / "dice_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "dice"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"split": SPLIT, "samples": len(rows), "mean_per_image_dice": average_dice,
               "checkpoint_epoch": checkpoint["epoch"], "threshold": 0.5,
               "image_size": [96, 96]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{SPLIT}: {len(rows)} images | Average Dice={average_dice:.6f}")
    print(f"Saved results: {output_dir}")


if __name__ == "__main__":
    main()
