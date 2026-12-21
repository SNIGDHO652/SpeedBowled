"""Build the offline SpeedBowled candidate scorer and circle regressor.

Run from the repository root with numpy, opencv-python, torch>=2.6 and onnx.
The separate seed tests candidate crops, never full-video detection accuracy.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
COLORS = [
    (186, 31, 28),
    (131, 14, 17),
    (219, 30, 83),
    (238, 236, 224),
    (209, 74, 49),
    (241, 114, 162),
    (220, 218, 115),
    (125, 36, 44),
]
BACK = [
    (69, 119, 48),
    (196, 157, 95),
    (82, 127, 158),
    (66, 59, 64),
    (176, 183, 180),
    (113, 129, 101),
    (38, 95, 81),
]
Y, X = np.mgrid[:64, :64].astype(np.float32) + 0.5


def scene(g, ball):
    u, n = g.uniform, g.integers
    base = np.array(BACK[n(len(BACK))], np.float32) * u(0.48, 1.26)
    bg = g.normal(0, u(3, 31), (n(2, 13), n(2, 13), 3)).astype(np.float32)
    image = cv2.resize(bg, (64, 64)) + base
    for _ in range(n(5)):
        color = tuple(float(x) for x in g.uniform(8, 230, 3))
        cv2.line(
            image, tuple(n(-10, 75, 2)), tuple(n(-10, 75, 2)), color, int(n(1, 12))
        )
    # Include imperfect candidate positions and inaccurate bounding radii.
    x, y = g.normal(32, 4.5, 2).clip(21, 43)
    r = float(np.clip(g.normal(15.3, 2.75), 8.5, 21))
    paint = np.array(COLORS[n(len(COLORS))], np.float32) * u(0.57, 1.20)
    if ball:
        dx, dy = (X - x) / r, (Y - y) / r
        d2 = dx * dx + dy * dy
        z = np.sqrt(np.maximum(0, 1 - d2))
        a = u(-3.14, 3.14)
        diffuse = z * 0.7 + math.cos(a) * dx * 0.5 + math.sin(a) * dy * 0.5
        shade = (0.56 + np.maximum(0, diffuse) * 0.57)[..., None]
        leather = shade * paint + (np.maximum(diffuse, 0) ** 13)[..., None] * u(20, 220)
        if u() < 0.86:
            tilt = u(-3.14, 3.14)
            across = dx * math.cos(tilt) + dy * math.sin(tilt) + u(-0.75, 0.75) * z
            along = dy * math.cos(tilt) - dx * math.sin(tilt)
            stitch = (np.abs(np.abs(across) - 0.055) < u(0.025, 0.057)) & (
                np.sin(along * 42) > -0.45
            )
            leather[stitch] = 0.45 * leather[stitch] + 0.55 * u(95, 250)
        alpha = np.clip((1 - d2) * r * 0.5 + 0.5, 0, 1)[..., None]
        image = image * (1 - alpha) + leather * alpha
    elif u() < 0.82:
        # Hard distractors: similarly colored patches, elongated ovals and lines.
        color = tuple(float(q) for q in paint)
        half = int(r)
        c = (round(x), round(y))
        if u() < 0.5:
            cv2.ellipse(
                image, c, (half, int(r * u(0.25, 0.75))), u(0, 180), 0, 360, color, -1
            )
        else:
            cv2.rectangle(
                image,
                (c[0] - half, c[1] - int(r * 0.85)),
                (c[0] + half, c[1] + half),
                color,
                -1,
            )
    if u() < 0.52:
        k = int(n(2, 12))
        kernel = np.zeros((k, k), np.float32)
        cv2.line(kernel, (0, int(n(k))), (k - 1, int(n(k))), 1, 1)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    side = int(n(17, 90))
    img = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    img = np.clip(img + g.normal(0, u(1, 12), img.shape), 0, 255).astype(np.uint8)
    if u() < 0.38:
        buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(n(42, 96))])[1]
        img = cv2.imdecode(buf, 1)
    return cv2.resize(img, (64, 64)), (
        (x - 32) / 64,
        (y - 32) / 64,
        r / 64,
        float(ball),
    )


def dataset(size, seed):
    g = np.random.default_rng(seed)
    ims = np.empty((size, 64, 64, 3), np.uint8)
    ys = np.empty((size, 4), np.float32)
    for i in range(size):
        ims[i], ys[i] = scene(g, i % 3 != 0)
    return TensorDataset(
        torch.from_numpy(ims).permute(0, 3, 1, 2), torch.from_numpy(ys)
    )


def build(count, epochs):
    torch.manual_seed(71)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(2048, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    ).to(device)
    train = DataLoader(dataset(count, 4167), batch_size=128, shuffle=True)
    val = DataLoader(dataset(1200, 8032), batch_size=128)
    test = DataLoader(dataset(1800, 92513), batch_size=128)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)

    @torch.no_grad()
    def check(loader):
        model.eval()
        pred = torch.cat([model(x.to(device) / 255.0).cpu() for x, _ in loader])
        y = loader.dataset.tensors[1]
        pos = y[:, 3].bool()
        error = (pred[pos, :3] - y[pos, :3]).abs() * 64
        delta = torch.linalg.vector_norm(error[:, :2], dim=1)
        return {
            "positive_count": int(pos.sum()),
            "negative_count": int((~pos).sum()),
            "positive_recall": float((pred[pos, 3] > 0).float().mean()),
            "negative_specificity": float((pred[~pos, 3] <= 0).float().mean()),
            "center_mae_px": float(delta.mean()),
            "radius_mae_px": float(error[:, 2].mean()),
            "baseline_center_mae_px": float(
                (64 * torch.linalg.vector_norm(y[pos, :2], dim=1)).mean()
            ),
            "baseline_radius_mae_px": float((64 * y[pos, 2] - 16).abs().mean()),
        }

    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for x, y in train:
            pred = model(x.to(device) / 255.0)
            y = y.to(device)
            pos = y[:, 3] > 0
            loc = nn.functional.smooth_l1_loss(pred[pos, :3], y[pos, :3], beta=0.02)
            logit = nn.functional.binary_cross_entropy_with_logits(pred[:, 3], y[:, 3])
            loss = loc + logit * 0.022
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        scores = check(val)
        score = (
            scores["center_mae_px"]
            + scores["radius_mae_px"]
            + 2 * (2 - scores["positive_recall"] - scores["negative_specificity"])
        )
        print(epoch + 1, round(score, 4), scores, flush=True)
        if score < best:
            best = score
            saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    scores = check(test)
    model.cpu().eval()
    dst = ROOT / "site/lab/starter.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 64, 64),
        str(dst),
        input_names=["rgb"],
        output_names=["circle"],
        opset_version=13,
        dynamo=False,
    )
    (ROOT / "native/assets/starter.onnx").write_bytes(dst.read_bytes())
    results = {
        "generated_training_crops": count,
        "validation_crops": 1200,
        "epochs": epochs,
        "test_crops": 1800,
        "test_metrics_64px_crops": scores,
    }
    (ROOT / "models/starter-test.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--count", type=int, default=18000)
    cli.add_argument("--epochs", type=int, default=20)
    args = cli.parse_args()
    build(args.count, args.epochs)
