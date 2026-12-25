# Scientific audit | ea7ae2f

[Manifest and captions](../figure_manifest.md) · [Verification source](../verify.py) · [Architecture TSV](model_architecture.tsv) · [Trace](trace.txt)

## What was measured

The verifier imports the checked definitions in [scripts/figure_evidence.py](../../../scripts/figure_evidence.py). It runs the isolated predict function from [drive.py](../../../drive.py) on CPU, without starting the server. It loads simulator_experiments/nvidia_sobel_recovery/best_model.pth with strict matching and weights_only, evaluates [NvidiaSobelCNN](../../../src/model.py) and records hooks on every leaf and the complete model. The SHA-256 is 88d64738e209e229ba798838e7502209dc0586ba02cfabc9353821d2fb4f4c24. The returned value for 011290.jpg was −0.10194157. No prediction is presented as ground truth.

Frame decoding uses OpenCV BGR. [crop_road](../../../src/dip/roi.py) starts at int(0.25 H), row 40 of 160 for this 320-pixel-wide image. The retained 320 × 120 crop is resized with INTER_AREA to 200 × 66, converted BGR to RGB, permuted into NCHW and divided by 255 in float32. [preprocess_image](../../../src/dip/preprocess.py) implements the same crop and resize. Conversion and scaling happen separately. The first three channels of Conv1 matched the independent RGB preprocessing exactly.

The inherited forward function computes Y = 0.299 R + 0.587 G + 0.114 B. It replicates one pixel at every border and applies PyTorch conv2d (cross-correlation) with two fixed kernels. Kx has rows (−1,0,1), (−2,0,2), (−1,0,1), divided by 4. Ky is its transpose. The nonpersistent buffer has no gradients. E = clamp(√(Gx² + Gy²), 0, 1). The reconstructed float32 concatenation [R,G,B,E] was bitwise equal to the captured Conv1 input. The derivative preview maps (G+1)/2 to grayscale. Other scalar previews use their direct [0,1] range. PNG quantization rounds to the nearest 8-bit code.

| Operation | Output per sample | Kernel / stride / pad | Following activation | Trainable |
|---|---|---|---|---:|
| Input | 3 × 66 × 200 | — | — | 0 |
| Fixed branch and join | 4 × 66 × 200 | 3 × 3 / 1 / replicate 1 | magnitude, clamp | 0 |
| Conv 1 | 24 × 31 × 98 | 5 × 5 / 2 / 0 | ELU | 2,424 |
| Conv 2 | 36 × 14 × 47 | 5 × 5 / 2 / 0 | ELU | 21,636 |
| Conv 3 | 48 × 5 × 22 | 5 × 5 / 2 / 0 | ELU | 43,248 |
| Conv 4 | 64 × 3 × 20 | 3 × 3 / 1 / 0 | ELU | 27,712 |
| Conv 5 | 64 × 1 × 18 | 3 × 3 / 1 / 0 | ELU | 36,928 |
| Flatten | 1,152 | — | — | 0 |
| Dense | 100 | — | ELU | 115,300 |
| Dense | 50 | — | ELU | 5,050 |
| Dense | 10 | — | ELU | 510 |
| Linear | 1 | — | none | 11 |
| **Total** | | | | **252,819** |

The encoder has no pooling or batch normalization. All eight ELUs have α = 1. The last linear returns N × 1. Squeezing index 1 yields N, with one value at deployment. Model clipping applies only to the edge plane. The steering command is bounded downstream. The TSV includes the leading batch axis, with N = 1.

## Training protocol versus recorded evidence

The source is [experiments/steer-train.ipynb](../../../experiments/steer-train.ipynb). Its code cells were read without running training. Recorded CSV histories support the plotted values. A configured seed is evidence of the intended recipe. Replaying each historical environment and confirming its exact RNG state is **NOT VERIFIED**.

- **Partition.** Map 1 and map 2 use separate ordered row indices and numpy.array_split into 20 blocks each. Zero-based validation blocks are 3, 10, 17 and test blocks 5, 12, 19. The other 14 train. Each block loses 30 rows per end before filtering speed ≥ 1. The 14/3/3 counts refer to blocks alone. Neither public driving log is committed. The two sets of manifests in outputs/split and outputs/split_segmented belong to SullyChen. Row counts checked in train/validation/test order were 44,677/9,474/9,474 and 43,301/8,150/9,474.
- **Camera and recovery.** Training expands each retained row with center, left and right offsets 0, +0.20 and −0.20, clipped to [−1,1]. Validation and test use center views. A center training view shifts with probability 0.7 by an integer dx drawn uniformly from −16 to +16 pixels. Replicated borders fill exposed columns and the label adds 0.01 dx. A separate flip draw of probability 0.5 negates steering, including on side views. Final labels are clipped to [−1,1]. The verifier applied the original dataset method to the timestamp-matched triplet with fixed draws for the illustrated example.
- **Sampler.** Weight ×1.5 for absolute base steering ≥ 0.1, ×2 for center. Normalize within map, sample with replacement for the dataset length. Batch 32. Seed 42 for the sampler, Python, NumPy, PyTorch and CUDA in the NVIDIA run.
- **Optimization.** NVIDIA starts from scratch with the last linear weights scaled by 0.01 and bias zero. Adam learning rate 0.0001, Smooth L1 β = 0.1, at most 30 epochs. The evaluation routine clips predictions to [−1,1]. Turns have absolute target ≥ 0.1. Balanced MAE is the unweighted mean of straight and turn MAE. Strict improvements save weights, seven misses stop training. The separate Custom recovery recipe starts from public_3cam_sobel, uses Adam 0.00003, batch 32, the same loss and eight epochs. The original fine-tuning invocation is **NOT VERIFIED** in the export.
- **Records.** All eight simulator histories and 20 road-image histories were checked for finite data and sequential epochs. Balanced MAE was recomputed from each recorded pair of stratum MAEs to tolerance 1e−7. Sample-level error recomputation is **NOT VERIFIED** without raw predictions and labels. The deployment history reaches its minimum at 17 of 24. A state dictionary alone cannot prove which epoch produced the file.

| Public simulator validation history | Epoch | Overall MAE | Turn MAE | Balanced MAE |
|---|---:|---:|---:|---:|
| public_3cam_scratch | 15 | 0.20395 | 0.30788 | 0.21961 |
| public_3cam_sobel | 19 | 0.19681 | 0.30508 | 0.21312 |
| sobel_recovery | 7 | 0.20095 | 0.29506 | 0.21513 |
| nvidia_sobel_recovery | 17 | 0.19933 | 0.29761 | 0.21414 |

[Full precision](validation.csv). Epoch 16 has lower turn error (0.29166) than 17, but a higher balanced error (0.21483). No causal interpretation is supported by this configuration comparison.

**Offline test, separate from validation.** [Combined public results](../../../simulator_experiments/public_3cam_sobel/test_results.csv) give overall/turn/balanced MAE of 0.19397/0.31241/0.21321 for Custom RGB and 0.19516/0.31155/0.21407 for Custom Sobel. [Scratch results](../../../simulator_experiments/public_3cam_scratch/test_results.csv) repeat the RGB measurement. The [top-level results](../../../simulator_experiments/test_results.csv) concern pretrained and from_scratch. Both recovery test results are **NOT VERIFIED**.

**Road images.** Inspected experiments/sullychen/build_cache.py, build_cache_roi40.py, train_dip_multiseed.py, train_roi40_multiseed.py and train_leaky.py. The raw angle labels use their own scale. Both caches load the balanced split. Unsharp masking is applied to train and validation at 25% crop. At 40% crop the hidden regressor changes from ReLU to LeakyReLU with slope 0.01. The recorded comparison uses seed identifiers 42, 123, 2026 and 3407. Trainer definitions use Adam 0.001, batch 32, Huber δ = 10 and minimum validation MAE. [Paired observations](paired.csv) retain individual runs. Missing caches prevent verification of byte-identical inputs across historical runs.

## Simulator controller and limits of inference

[drive.py](../../../drive.py) loads one image-only CNN. The steering command is clip(raw, −1, 1). Linear interpolation maps |steering| at 0, .03, .06, .10, .20, .30, .60 and 1 to 30, 30, 25, 20, 16, 13, 10 and 8 mph respectively, with a ceiling of 30. See [extracted knots](speed.csv).

1. Prediction time ≥ 100 ms or a gap ≥ 130 ms sets a per-session two-second lag window with a 13 mph cap. Retriggering resets expiry.
2. When a prior target exists, increases are limited to 5 mph per second times elapsed seconds clamped to [0,0.25]. Decreases are immediate.
3. The signed throttle is clip(0.25 × (target − measured speed), −1, 1). Negative commands request braking. The server emits steering_angle and throttle. Speed enters this controller and the diagnostics, never the CNN.
4. After speed reaches 2 mph, speed below 0.5 with throttle ≥ 0.95 for at least four seconds triggers a warning. Clearing the condition resets timer and warning. STUCK does not override control.
5. The CSV records elapsed time, frame, receive FPS, inference ms, raw angle, steering, speed, target speed, throttle and warning flag. Flush every 100 frames, console summary every 150. Connection resets session state and sends zeros. Disconnect clears session state.

No simulator session or training process was started. The committed JPEGs lack synchronized intervention or lap records. Successful laps, closed-loop success rate, and runtime performance on those specific frames are **NOT VERIFIED**.
