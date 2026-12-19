"""Train a small image refiner on user-supplied crops. See README for labels."""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Crops(Dataset):
    def __init__(self, csv_path, split):
        self.root = csv_path.parent
        with csv_path.open(encoding="utf-8-sig") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if not self.rows:
            raise ValueError(
                f"No {split} rows. Split by recording, not adjacent frames."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as im:
            if im.width != im.height:
                raise ValueError("Use square crops.")
            pixels = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        x = torch.frombuffer(bytearray(pixels.tobytes()), dtype=torch.uint8)
        y = torch.tensor([float(row[k]) for k in ("dx", "dy", "radius")])
        if not (y[:2].abs().max() <= 0.25 and 0.025 <= y[2] <= 0.49):
            raise ValueError("Invalid normalized center or radius")
        return x.reshape(64, 64, 3).permute(2, 0, 1).float() / 255, y


def train(args):
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_set, valid = [
        DataLoader(Crops(args.labels, s), batch_size=32, shuffle=s == "train")
        for s in ("train", "val")
    ]
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 64),
        nn.ReLU(),
        nn.Linear(64, 3),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss = nn.SmoothL1Loss(beta=0.02)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_set:
            opt.zero_grad()
            loss(model(x.to(device)), y.to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            err = sum(
                (model(x.to(device)) - y.to(device)).abs().sum().item()
                for x, y in valid
            ) / (3 * len(valid.dataset))
            print(f"Epoch {epoch + 1}  validation MAE in crop units {err:.6f}")
            if err < best:
                best = err
                torch.onnx.export(
                    model,
                    torch.zeros(1, 3, 64, 64, device=device),
                    args.output,
                    opset_version=13,
                    dynamo=False,
                    input_names=["rgb"],
                    output_names=["circle"],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--output", default="refiner.onnx")
    train(parser.parse_args())
