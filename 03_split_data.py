from pathlib import Path
import random
import json

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "PennFudanPed" / "PNGImages"

image_paths = sorted(IMAGE_DIR.glob("*.png"))

image_names = [path.name for path in image_paths]

random.seed(42)
random.shuffle(image_names)

train_names = image_names[:136]
val_names = image_names[136:153]
test_names = image_names[153:]

splits = {
    "train": train_names,
    "val": val_names,
    "test": test_names
}

output_path = ROOT / "data" / "splits.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(splits, file, indent=2)
