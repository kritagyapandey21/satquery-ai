"""Train a small U-Net SAR water segmenter on Sen1Floods11 (hand-labelled split).

Compared against the app's original baseline (VV dB + Otsu threshold) with
water-class IoU and F1 on the official test split and the held-out Bolivia
region, as listed in the project report's evaluation plan.

Input channels: [VV_norm, VH_norm, vh_available]. During training VH is dropped
25% of the time (channel zeroed, flag 0) so the same model also handles VV-only
rasters.

Usage:
    .venv\\Scripts\\python.exe training\\train_sar_water.py --data datasets\\sen1floods11

Outputs:
    models/sar_water_unet.pt
    models/sar_water_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from satquery.sar_model import SmallUNet, normalise_sar  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(root: Path, split: str):
    rows = [r for r in csv.reader(open(root / f"flood_{split}_data.csv")) if r]
    images, labels = [], []
    for s1_name, label_name in rows:
        with rasterio.open(root / "S1Hand" / s1_name) as ds:
            sar = ds.read().astype("float32")  # (2, H, W) VV, VH in dB
        with rasterio.open(root / "LabelHand" / label_name) as ds:
            label = ds.read(1).astype("int8")
        label[~np.isfinite(sar).all(axis=0)] = -1
        images.append(sar)
        labels.append(label)
    return np.stack(images), np.stack(labels)


def make_input(sar_db: np.ndarray, drop_vh: bool) -> np.ndarray:
    vv = sar_db[0]
    vh = None if drop_vh else sar_db[1]
    return normalise_sar(vv, vh)


def counts(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    valid = label >= 0
    p, t = pred[valid].astype(bool), label[valid].astype(bool)
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()],
                    dtype=np.int64)


def summarise(c: np.ndarray) -> dict:
    tp, fp, fn, tn = c.tolist()
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"water_iou": round(iou, 4), "water_f1": round(f1, 4),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "pixel_accuracy": round((tp + tn) / max(tp + fp + fn + tn, 1), 4),
            "valid_pixels": int(tp + fp + fn + tn)}


def otsu_predict(sar_db: np.ndarray) -> np.ndarray:
    vv = sar_db[0]
    finite = vv[np.isfinite(vv)]
    if finite.size < 10:
        return np.zeros(vv.shape, dtype=np.uint8)
    return (np.nan_to_num(vv, nan=0.0) <= threshold_otsu(finite)).astype(np.uint8)


@torch.no_grad()
def unet_predict(model, sar_db: np.ndarray, drop_vh: bool = False) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(make_input(sar_db, drop_vh))[None]
    return (torch.sigmoid(model(x))[0, 0].numpy() > 0.5).astype(np.uint8)


def evaluate(model, images, labels, methods=None) -> dict:
    out = {}
    all_methods = {
        "otsu_baseline": otsu_predict,
        "unet_vv_vh": lambda s: unet_predict(model, s, False),
        "unet_vv_only": lambda s: unet_predict(model, s, True),
    }
    for name, fn in all_methods.items():
        if methods and name not in methods:
            continue
        total = np.zeros(4, dtype=np.int64)
        for sar, label in zip(images, labels):
            total += counts(fn(sar), label)
        out[name] = summarise(total)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/sen1floods11"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--crops-per-chip", type=int, default=2)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading Sen1Floods11 hand-labelled splits ...")
    train_x, train_y = load_split(args.data, "train")
    valid_x, valid_y = load_split(args.data, "valid")
    test_x, test_y = load_split(args.data, "test")
    bol_x, bol_y = load_split(args.data, "bolivia")
    water_share = float((train_y == 1).sum() / max((train_y >= 0).sum(), 1))
    print(f"train={len(train_x)} valid={len(valid_x)} test={len(test_x)} "
          f"bolivia={len(bol_x)}; train water share={water_share:.3f}")

    model = SmallUNet()
    params = sum(p.numel() for p in model.parameters())
    print(f"SmallUNet parameters: {params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(train_x) * args.crops_per_chip / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    pos_weight = torch.tensor([min((1 - water_share) / max(water_share, 1e-3), 5.0)])

    best_iou, best_state, history = -1.0, None, []
    started = time.time()
    size = train_x.shape[-1]
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.repeat(np.arange(len(train_x)), args.crops_per_chip)
        np.random.shuffle(order)
        t0, running = time.time(), 0.0
        for start in range(0, len(order), args.batch_size):
            xs, ys = [], []
            for i in order[start:start + args.batch_size]:
                r = random.randint(0, size - args.crop)
                c = random.randint(0, size - args.crop)
                sar = train_x[i][:, r:r + args.crop, c:c + args.crop]
                lab = train_y[i][r:r + args.crop, c:c + args.crop]
                x = make_input(sar, drop_vh=random.random() < 0.25)
                k = random.randint(0, 3)
                x, lab = np.rot90(x, k, (1, 2)), np.rot90(lab, k)
                if random.random() < 0.5:
                    x, lab = x[:, :, ::-1], lab[:, ::-1]
                xs.append(np.ascontiguousarray(x))
                ys.append(np.ascontiguousarray(lab))
            x = torch.from_numpy(np.stack(xs))
            y = torch.from_numpy(np.stack(ys).astype("int64"))
            valid = (y >= 0).float()
            target = (y == 1).float()
            logits = model(x)[:, 0]
            bce = F.binary_cross_entropy_with_logits(
                logits, target, weight=valid, pos_weight=pos_weight, reduction="sum"
            ) / valid.sum().clamp(min=1)
            prob = torch.sigmoid(logits) * valid
            dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + (target * valid).sum() + 1)
            loss = bce + dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
        val = evaluate(model, valid_x, valid_y, ["unet_vv_vh"])["unet_vv_vh"]
        history.append({"epoch": epoch, "loss": round(running / steps_per_epoch, 4),
                        "val_water_iou": val["water_iou"],
                        "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch:2d} loss={running / steps_per_epoch:.4f} "
              f"val_iou={val['water_iou']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val["water_iou"] > best_iou:
            best_iou = val["water_iou"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    results = {
        "valid": evaluate(model, valid_x, valid_y),
        "test": evaluate(model, test_x, test_y),
        "bolivia_heldout_region": evaluate(model, bol_x, bol_y),
    }
    for split, res in results.items():
        print(f"[{split}] Otsu IoU={res['otsu_baseline']['water_iou']:.4f}  "
              f"U-Net IoU={res['unet_vv_vh']['water_iou']:.4f}  "
              f"U-Net(VV only) IoU={res['unet_vv_only']['water_iou']:.4f}")

    torch.save({"arch": "SmallUNet", "state_dict": best_state,
                "trained_on": "Sen1Floods11 hand-labelled train split (Sentinel-1 VV/VH dB)",
                "test_water_iou": results["test"]["unet_vv_vh"]["water_iou"]},
               args.out / "sar_water_unet.pt")
    report = {
        "task": "SAR water segmentation",
        "dataset": "Sen1Floods11 hand-labelled (Bonafilia et al. 2020), official splits",
        "seed": args.seed,
        "split_sizes": {"train": len(train_x), "valid": len(valid_x),
                        "test": len(test_x), "bolivia": len(bol_x)},
        "hyperparameters": {"epochs": args.epochs, "crop": args.crop,
                            "crops_per_chip": args.crops_per_chip,
                            "batch_size": args.batch_size, "lr": args.lr,
                            "loss": "masked BCE (pos_weight) + Dice",
                            "vh_dropout": 0.25, "parameters": params},
        "training_minutes": round((time.time() - started) / 60, 1),
        "hardware": "CPU only",
        "results": results,
        "history": history,
    }
    (args.out / "sar_water_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
