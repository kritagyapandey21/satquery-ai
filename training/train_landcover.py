"""Fine-tune a remote-sensing land-cover classifier on EuroSAT (Sentinel-2 RGB).

This is the project's CPU-trainable remote-sensing adaptation: an ImageNet
ResNet-18 is fine-tuned on open Sentinel-2 data and compared against an
"untuned" baseline (frozen ImageNet features + linear head). The resulting
weights power ``TrainedRSBackend`` in the web app.

Usage (from the project root):

    .venv\\Scripts\\python.exe training\\train_landcover.py --data datasets\\eurosat

Outputs:
    models/landcover_resnet18.pt      weights + class names + preprocessing
    models/landcover_metrics.json     baseline vs fine-tuned metrics, seed, sizes
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_root(data: Path) -> Path:
    """Return the folder that directly contains the ten class folders."""
    for candidate in [data, *data.rglob("*")]:
        if candidate.is_dir() and (candidate / "Forest").is_dir():
            return candidate
    raise SystemExit(f"Could not find EuroSAT class folders under {data}")


def load_dataset(root: Path) -> tuple[np.ndarray, np.ndarray]:
    images, labels = [], []
    for index, name in enumerate(CLASSES):
        files = sorted((root / name).glob("*.jpg"))
        for path in files:
            with Image.open(path) as image:
                images.append(np.asarray(image.convert("RGB").resize(
                    (IMAGE_SIZE, IMAGE_SIZE)), dtype=np.uint8))
            labels.append(index)
        print(f"  {name:22s} {len(files):5d}")
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def stratified_split(labels: np.ndarray, seed: int,
                     val: float = 0.15, test: float = 0.15):
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test))
        n_val = int(round(len(idx) * val))
        test_idx += idx[:n_test].tolist()
        val_idx += idx[n_test:n_test + n_val].tolist()
        train_idx += idx[n_test + n_val:].tolist()
    return (np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx))


def to_tensor(batch: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x: torch.Tensor) -> torch.Tensor:
    """Overhead imagery has no canonical orientation: flips + 90° rotations,
    plus mild brightness/contrast jitter."""
    if random.random() < 0.5:
        x = x.flip(3)
    if random.random() < 0.5:
        x = x.flip(2)
    k = random.randint(0, 3)
    if k:
        x = torch.rot90(x, k, dims=(2, 3))
    scale = 1.0 + (torch.rand(x.shape[0], 1, 1, 1) - 0.5) * 0.2
    shift = (torch.rand(x.shape[0], 1, 1, 1) - 0.5) * 0.2
    return x * scale + shift


def build_model(num_classes: int) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(images), batch_size):
        logits = model(to_tensor(images[start:start + batch_size]))
        probs.append(F.softmax(logits, dim=1).numpy())
    return np.concatenate(probs)


def metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = probs.argmax(1)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(labels, pred):
        confusion[t, p] += 1
    per_class = {}
    f1s = []
    for i, name in enumerate(CLASSES):
        tp = confusion[i, i]
        precision = tp / max(confusion[:, i].sum(), 1)
        recall = tp / max(confusion[i].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        f1s.append(f1)
        per_class[name] = {"precision": round(float(precision), 4),
                           "recall": round(float(recall), 4),
                           "f1": round(float(f1), 4),
                           "support": int(confusion[i].sum())}
    # Expected calibration error (15 bins) for the confidence the app reports.
    conf = probs.max(1)
    correct = (pred == labels).astype(float)
    ece = 0.0
    edges = np.linspace(0, 1, 16)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return {"accuracy": round(float(correct.mean()), 4),
            "macro_f1": round(float(np.mean(f1s)), 4),
            "ece": round(float(ece), 4),
            "per_class": per_class,
            "confusion_matrix": confusion.tolist()}


def linear_probe(images, labels, train_idx, val_idx, test_idx) -> dict:
    """Untuned baseline: frozen ImageNet ResNet-18 features + logistic head."""
    print("\n[baseline] extracting frozen ImageNet features ...")
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval()
    feats = []
    with torch.no_grad():
        for start in range(0, len(images), 256):
            feats.append(backbone(to_tensor(images[start:start + 256])))
    feats = torch.cat(feats)
    head = nn.Linear(feats.shape[1], len(CLASSES))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(labels)
    tr = torch.from_numpy(train_idx)
    for epoch in range(60):
        perm = tr[torch.randperm(len(tr))]
        for start in range(0, len(perm), 512):
            idx = perm[start:start + 512]
            loss = F.cross_entropy(head(feats[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        probs = F.softmax(head(feats[torch.from_numpy(test_idx)]), 1).numpy()
        val_probs = F.softmax(head(feats[torch.from_numpy(val_idx)]), 1).numpy()
    result = metrics(probs, labels[test_idx])
    result["val_accuracy"] = metrics(val_probs, labels[val_idx])["accuracy"]
    print(f"[baseline] test accuracy {result['accuracy']:.4f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/eurosat"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=0,
                        help="pilot mode: use only N images per class")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    root = find_root(args.data)
    print(f"Loading EuroSAT from {root}")
    images, labels = load_dataset(root)
    if args.limit_per_class:
        keep = np.concatenate([np.flatnonzero(labels == c)[:args.limit_per_class]
                               for c in range(len(CLASSES))])
        images, labels = images[keep], labels[keep]
    train_idx, val_idx, test_idx = stratified_split(labels, args.seed)
    print(f"Split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    baseline = linear_probe(images, labels, train_idx, val_idx, test_idx)

    model = build_model(len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(train_idx) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.15)

    history = []
    best_val, best_state = -1.0, None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(train_idx)
        running, seen, t0 = 0.0, 0, time.time()
        for step, start in enumerate(range(0, len(perm), args.batch_size), 1):
            idx = perm[start:start + args.batch_size]
            x = augment(to_tensor(images[idx]))
            y = torch.from_numpy(labels[idx])
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(idx)
            seen += len(idx)
            if step % 50 == 0:
                rate = (time.time() - t0) / step
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} "
                      f"loss {running / seen:.4f} ({rate:.2f}s/step)", flush=True)
        val = metrics(predict(model, images[val_idx]), labels[val_idx])
        history.append({"epoch": epoch, "train_loss": round(running / seen, 4),
                        "val_accuracy": val["accuracy"],
                        "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: train_loss={running / seen:.4f} "
              f"val_acc={val['accuracy']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val["accuracy"] > best_val:
            best_val = val["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    finetuned = metrics(predict(model, images[test_idx]), labels[test_idx])
    finetuned["val_accuracy"] = best_val
    print(f"\n[fine-tuned] test accuracy {finetuned['accuracy']:.4f} "
          f"(baseline {baseline['accuracy']:.4f})")

    torch.save({
        "arch": "resnet18",
        "state_dict": best_state,
        "classes": CLASSES,
        "mean": MEAN,
        "std": STD,
        "image_size": IMAGE_SIZE,
        "trained_on": "EuroSAT RGB (Sentinel-2, 10 m, 64x64)",
        "test_accuracy": finetuned["accuracy"],
    }, args.out / "landcover_resnet18.pt")

    report = {
        "task": "land-cover scene classification (remote-sensing adaptation)",
        "dataset": "EuroSAT RGB, Helber et al. 2019, Zenodo record 7711810",
        "seed": args.seed,
        "split_sizes": {"train": len(train_idx), "val": len(val_idx),
                        "test": len(test_idx)},
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size,
                            "lr": args.lr, "optimizer": "AdamW + OneCycle",
                            "label_smoothing": 0.05,
                            "augmentation": "flips, rot90, brightness/contrast"},
        "training_minutes": round((time.time() - started) / 60, 1),
        "hardware": "CPU only",
        "baseline_untuned_linear_probe": baseline,
        "finetuned_resnet18": finetuned,
        "history": history,
        "classes": CLASSES,
    }
    (args.out / "landcover_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved model and metrics to {args.out.resolve()}")


if __name__ == "__main__":
    main()
