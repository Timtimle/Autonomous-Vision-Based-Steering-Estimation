# Steering CNN paired validation experiment

## Run on Kaggle

Enable a GPU, attach the numbered JPEGs for SullyChen 07012018, and make the six historical **best** checkpoints available in the session. Use a checkout with both manifest directories. The historical helper restores rows from the hash-checked chronological CSVs after initializing the current segmented loader. Use the same runtime for all arms.

1. Set the checkout and image locations in a notebook cell.

   ```python
   import os
   from pathlib import Path
   PROJECT = Path("/kaggle/working/steering-project")
   os.chdir(PROJECT)
   images = Path("/kaggle/input/YOUR-IMAGE-MOUNT/07012018/data")
   assert (images / "0.jpg").is_file()
   os.environ["STEERING_IMAGES"] = str(images)
   ```

2. Create the six-entry manifest. Replace the six example paths with the real Kaggle checkpoint paths, retaining their seed and loss assignments. Relative paths also work and resolve from the manifest's directory. The `x` mode prevents overwriting an existing manifest.

   ```python
   import csv
   paths = {
       "mse": ["/path/to/mse_42.pth", "/path/to/mse_123.pth", "/path/to/mse_2026.pth"],
       "weighted_mse": ["/path/to/w_42.pth", "/path/to/w_123.pth", "/path/to/w_2026.pth"],
   }
   with open("/kaggle/working/six.csv", "x", newline="") as f:
       w = csv.writer(f)
       w.writerow(["loss", "seed", "path"])
       for loss, files in paths.items():
           w.writerows((loss, seed, p) for seed, p in zip([42, 123, 2026], files))
   ```

3. Run the historical evaluation first in a notebook cell.

   ```bash
   %%bash
   python -m experiments.evaluate_checkpoints --manifest /kaggle/working/six.csv \
     --images "$STEERING_IMAGES" --device cuda --workers 2 \
     --out /kaggle/working/historical-validation
   ```

   `group_mae.csv` contains 30 rows: overall plus four bins per seed/loss. Bins are defined on the magnitude of the **target**, with left endpoints included. Thresholds use the original label units. Each row includes the model, zero-prediction and Train-median MAEs, count, and signed differences versus each constant. `paired.csv` compares the losses within seed. `provenance.json` identifies each checkpoint by SHA-256. If any overall MAE differs from the supplied four-decimal result by more than 0.001, the command retains the reports and exits with an error. Resolve that discrepancy before using the tables. Bare state dicts, state dicts under `model_state_dict`, `state_dict`, or `model`, and DataParallel's `module.` prefix are supported. Whole pickled models need a trusted state-dict export.

4. Run the prespecified comparison in a fresh output directory.

   ```bash
   %%bash
   python -m experiments.paired_dropout --loss mse --seeds 42 123 2026 --epochs 20 \
     --device cuda --workers 2 --images "$STEERING_IMAGES" \
     --out /kaggle/working/paired-dropout-mse
   ```

   Each invocation loads baseline JPEG tensors once, packs them into about 2.0 GiB of host RAM, and checks the exact float32 reconstruction of every frame. Allow additional RAM for PyTorch and workers. No prior Kaggle cache format is required. Both arms use the same in-memory tensors. Save the output directories as notebook outputs. Repeating a command requires a new output directory. A completed arm keeps its own epoch log, best checkpoint, and bin scores even if a later arm is interrupted. For a different seed list, loss, or epoch count the summary marks the run as exploratory.

## Prespecified protocol

The treatment is 20% elementwise dropout on the flattened pooled features immediately before the first dense layer. That layer alone has 122,880 weights. Removing random feature activations during training tests whether reliance on a few spatial features contributes to the early divergence between training and validation. The model disables dropout in evaluation. A scene shortcut and excessive capacity are hypotheses, while the steering-distribution shift is measured. Downweighting turns helped the historical mean but all three weighted runs still exceeded the constant-median MAE. Epoch-level early stopping already selects the best observed checkpoint.

Train a fresh control and treatment for each seed. Both use plain MSE, Adam at 0.001, batch size 32, the full Train set shuffled without replacement, and 20 epochs. They share initialization and minibatch order within seed. Each arm selects its first lowest full-Validation MAE. Apply the original ROI crop, area resize, RGB conversion, and normalization. Continued use of the exact same CSVs is verified by hash with normalized line endings. Use the historical results as external reference values for this experiment; exact historical shuffle order and Kaggle settings were unavailable locally.

The runner records configuration, source hashes and library versions in `protocol.json`. CUDA reproducibility can depend on hardware and software versions. Deterministic algorithms are requested with warnings enabled because some builds lack a deterministic backward kernel for adaptive average pooling. Retain the notebook log and use one runtime for both arms.

## Decision

Read `paired.csv` and `summary.json`. Negative paired differences favor dropout. Apply these rules only for the primary three-seed, 20-epoch MSE protocol.

- **Support the dropout hypothesis** if mean best MAE improves over the fresh paired control, at least two of three seeds improve, and mean MAE in the ≥30 group increases by at most 5% relative to control. The 5% cap is a prespecified research tolerance. Otherwise reject the improvement for this split.
- **Adopt dropout for the next DIP comparison** only if it also beats the Train-median baseline on average and in at least two seeds, and its mean beats the historical weighted mean of 6.5288. Otherwise retain the current reference protocol. Check both the 0–2 and ≥30 scores to see which driving regimes gained or lost accuracy.
- Report all three paired differences, the sample SD across seeds, winning epochs, and four bin MAEs regardless of outcome. Three seeds on one repeatedly used chronological Validation segment measure optimization variability on that segment. They do not establish performance on independent drives.
