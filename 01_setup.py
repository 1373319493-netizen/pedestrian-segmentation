from pathlib import Path
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SEED = 42
IMAGE_SIZE = (96, 96)
BATCH_SIZE = 8
LEARNING_RATE = 0.001
NUM_EPOCHS = 40


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in ("data", "checkpoints", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Project: {ROOT}")
    print("Setup ready. No training has started.")


if __name__ == "__main__":
    main()
