"""Evaluate the six historical best checkpoints on the frozen Validation CSV."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model import SteeringCNN
from .validation import SPLITS, dataset, fresh_dir, labels, predict, scores, write_csv, write_json


REPORTED = {
    ("mse", 42): 5.9640, ("mse", 123): 7.6926, ("mse", 2026): 6.9005,
    ("weighted_mse", 42): 6.4829, ("weighted_mse", 123): 6.9642,
    ("weighted_mse", 2026): 6.1392,
}


def load_models(manifest, device):
    models, provenance, seen = {}, [], set()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = (row["loss"].strip(), int(row["seed"]))
            if key not in REPORTED or key in models:
                raise ValueError(f"Unexpected or repeated condition {key}")
            path = (manifest.parent / row["path"].strip()).resolve(strict=True)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate checkpoint contents: {path}")
            seen.add(digest)
            state = torch.load(path, map_location="cpu", weights_only=True)
            for field in ("model_state_dict", "state_dict", "model"):
                if isinstance(state.get(field), dict):
                    state = state[field]
                    break
            if all(k.startswith("module.") for k in state):
                state = {k.removeprefix("module."): v for k, v in state.items()}
            model = SteeringCNN()
            model.load_state_dict(state, strict=True)
            models[key] = model.to(device)
            provenance.append(dict(loss=key[0], seed=key[1], path=str(path), sha256=digest))
    if models.keys() != REPORTED.keys():
        raise ValueError(f"Missing checkpoints: {REPORTED.keys() - models.keys()}")
    return models, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--images", type=Path, help="Directory containing the numbered JPEGs")
    parser.add_argument("--out", required=True, type=Path, help="New results directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    models, provenance = load_models(args.manifest, args.device)
    val = dataset("val", args.images)
    median = float(np.median(labels(dataset("train", args.images))))
    out = fresh_dir(args.out)
    y, predictions = predict(models, DataLoader(val, batch_size=32, num_workers=args.workers),
                             args.device)
    if not np.array_equal(y, labels(val)):
        raise ValueError("Validation labels do not match the manifest order")
    rows, overall = [], {}
    for key, pred in predictions.items():
        bins = scores(y, pred, median)
        overall[key] = bins[0]["mae"]
        for entry in bins:
            rows.append(dict(loss=key[0], seed=key[1], **entry))
    write_csv(out / "group_mae.csv", rows)
    by_key = {(r["loss"], r["seed"], r["group"]): r["mae"] for r in rows}
    pairs = [dict(seed=seed, group=group, mse=value,
                  weighted_mse=by_key["weighted_mse", seed, group],
                  weighted_minus_mse=by_key["weighted_mse", seed, group]-value)
             for (loss, seed, group), value in by_key.items() if loss == "mse"]
    write_csv(out / "paired.csv", pairs)
    checks = [dict(loss=k[0], seed=k[1], measured=v, reported=REPORTED[k],
                   difference=v-REPORTED[k]) for k,v in overall.items()]
    write_csv(out / "reproduction.csv", checks)
    write_json(out / "provenance.json", dict(checkpoints=provenance, splits=SPLITS,
               median=median, torch=str(torch.__version__), device=args.device))
    for row in checks:
        print(f"{row['loss']} {row['seed']}: {row['measured']:.5f} (reported {row['reported']:.4f})")
    if any(abs(row["difference"]) > 0.001 for row in checks):
        raise SystemExit("Historical MAE mismatch (>0.001). Inspect paths and preprocessing before interpreting bins.")


if __name__ == "__main__":
    main()
