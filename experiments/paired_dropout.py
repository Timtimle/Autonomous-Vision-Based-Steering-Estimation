"""Paired control and fixed dropout ablation, using the baseline CNN and DIP."""
import argparse
import csv
import hashlib
import os
import platform
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.model import SteeringCNN
from .validation import (DEFAULT_SEEDS, ROOT, SPLITS, dataset, fresh_dir, inputs,
                         labels, predict, preload, scores, write_csv, write_json)


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_pair_arm(args, seed, dropout, train, val_loader, median, weight_mean):
    seed_run(seed)
    model = SteeringCNN()
    if dropout:
        model.features.add_module("input_dropout", nn.Dropout(p=0.20))
    model.to(args.device)
    # Sampling must be independent of the random dropout masks.
    loader = DataLoader(train, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    arm = "dropout" if dropout else "control"
    path = fresh_dir(args.out / f"{arm}-{seed}")
    best = float("inf")
    best_bins = None
    with (path / "epochs.csv").open("x", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "train_objective", "val_mae"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = torch.zeros((), device=args.device, dtype=torch.float64)
            for images, angles in loader:
                images = inputs(images, args.device)
                angles = angles.to(args.device)
                optimizer.zero_grad()
                errors = (model(images) - angles).square()
                if args.loss == "weighted_mse":
                    weights = torch.where(angles.abs() >= 10, 0.5, 1.0)
                    errors = errors * weights / weight_mean
                loss = errors.mean()
                loss.backward()
                optimizer.step()
                total += loss.detach().double() * len(angles)
            objective = total.item() / len(train)
            if not np.isfinite(objective):
                raise ValueError("Non-finite training objective")
            target, predictions = predict({arm: model}, val_loader, args.device)
            bins = scores(target, predictions[arm], median)
            mae = bins[0]["mae"]
            log.writerow([epoch, objective, mae])
            file.flush()
            print(f"{arm} seed={seed} epoch={epoch} val_mae={mae:.5f}", flush=True)
            if mae < best:
                best = mae
                best_bins = [dict(arm=arm, seed=seed, epoch=epoch, **row) for row in bins]
                temp = path / "best.tmp"
                torch.save(dict(model_state_dict=model.state_dict(), seed=seed, epoch=epoch,
                                val_mae=mae, loss=args.loss, dropout=0.20 if dropout else 0,
                                splits=SPLITS), temp)
                temp.replace(path / "best.pth")
    write_csv(path / "best_bins.csv", best_bins)
    return best_bins


def compare(rows, seeds):
    by_key = {(r["arm"], r["seed"], r["group"]): r for r in rows}
    pairs = []
    for seed in seeds:
        for group in ("all", "0-2", "2-10", "10-30", "30+"):
            ctrl = by_key["control", seed, group]["mae"]
            trial = by_key["dropout", seed, group]["mae"]
            pairs.append(dict(seed=seed, group=group, control=ctrl, dropout=trial,
                              dropout_minus_control=trial-ctrl))
    overall = [r for r in pairs if r["group"] == "all"]
    tail = [r for r in pairs if r["group"] == "30+"]
    constant = by_key["control", seeds[0], "all"]["train_median_mae"]
    means = {arm: float(np.mean([r[arm] for r in overall])) for arm in ("control", "dropout")}
    wins = sum(r["dropout"] < r["control"] for r in overall)
    median_wins = sum(r["dropout"] < constant for r in overall)
    tail_ok = np.mean([r["dropout"] for r in tail]) <= 1.05 * np.mean([r["control"] for r in tail])
    improved = means["dropout"] < means["control"] and wins > len(seeds) / 2 and bool(tail_ok)
    return pairs, dict(mean_mae=means, sample_sd={
        arm: float(np.std([r[arm] for r in overall], ddof=1)) if len(seeds)>1 else None
        for arm in means}, paired_wins=wins, wins_against_median=median_wins,
        tail_guard_passed=bool(tail_ok), meets_improvement_rule=improved,
        meets_adoption_rule=improved and means["dropout"] < min(constant, 6.5288)
        and median_wins > len(seeds) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--loss", choices=["mse", "weighted_mse"], default="mse")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, help="JPEG preload workers")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use positive epochs and unique unsigned 32-bit seeds")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Some CUDA versions lack deterministic adaptive-average-pool backward.
    torch.use_deterministic_algorithms(True, warn_only=True)
    train_ds = dataset("train", args.images)
    val_ds = dataset("val", args.images)
    y = labels(train_ds)
    median = float(np.median(y))
    weight_mean = float(np.where(np.abs(y) >= 10, 0.5, 1.0).mean())
    fresh_dir(args.out)
    code = ("src/dataset.py", "src/model.py", "src/dip/roi.py", "src/dip/preprocess.py",
            "experiments/validation.py", "experiments/paired_dropout.py")
    write_json(args.out / "protocol.json", dict(
        seeds=args.seeds, loss=args.loss, epochs=args.epochs, batch_size=32, lr=0.001,
        optimizer="Adam", arms={"control": 0, "dropout": 0.2}, splits=SPLITS,
        images=str(train_ds.images.resolve()), train_median=median, weight_mean=weight_mean,
        code_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in code},
        device=args.device, gpu=(torch.cuda.get_device_name(args.device)
               if torch.device(args.device).type == "cuda" else None),
        python=platform.python_version(), torch=str(torch.__version__),
        numpy=np.__version__, opencv=cv2.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), deterministic="warn_only", tf32=False))
    train = preload(train_ds, args.workers)
    val = preload(val_ds, args.workers)
    val_loader = DataLoader(val, batch_size=32, shuffle=False)
    rows = []
    for seed in args.seeds:
        for dropout in (False, True):
            rows.extend(train_pair_arm(args, seed, dropout, train, val_loader, median, weight_mean))
    pairs, decision = compare(rows, args.seeds)
    decision["primary_protocol"] = (set(args.seeds) == set(DEFAULT_SEEDS)
                                    and args.loss == "mse" and args.epochs == 20)
    write_csv(args.out / "paired.csv", pairs)
    write_json(args.out / "summary.json", decision)
    print(decision)


if __name__ == "__main__":
    main()
