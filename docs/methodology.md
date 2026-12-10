# Methodology

This document records the current experimental setup for camera-based steering-angle regression. The reported numbers are **preliminary** and are not final test-set results.

## 1. Dataset and partitioning

The [SullyChen driving dataset](https://github.com/SullyChen/driving-datasets) contains 63,825 labeled frames in the selected `07012018` sequence. Image records are ordered by timestamp and assigned to non-overlapping chronological partitions:

| Partition | Frames |
| --- | ---: |
| Training | 44,677 |
| Validation | 9,474 |
| Test | 9,474 |

A gap of 100 frames is excluded at each split boundary to reduce dependence between neighboring frames. Chronological partitioning does not, by itself, eliminate all temporal or scene similarity.

The steering-label unit is **not yet independently verified**; errors are therefore reported in dataset label units, not assumed degrees.

## 2. Image preprocessing

For an input image `I` of height `H`, the baseline road region is:

```text
ROI(I) = I[int(0.25 * H):H, :]
```

The cropped image is resized to **200 × 66 pixels** using area interpolation, then represented as a `float32` RGB tensor with shape `3 × 66 × 200` and pixel values normalized to `[0, 1]`.

The following operations are implemented for controlled, **separate** ablations:

- **Gamma correction:** `I_out = 255 * (I_in / 255)^gamma`.
- **Gaussian filtering:** convolution with a Gaussian kernel to smooth spatial variations.
- **Unsharp masking:** `I_out = I + amount * (I - Gaussian(I))` to emphasize details.

None of these optional filters is applied to the baseline experiment unless explicitly enabled. Data preprocessing is kept consistent across the training and evaluation partitions.

![Preprocessing pipeline](../assets/preprocessing_pipeline.svg)

## 3. Network architecture

The `SteeringCNN` regression network is:

| Layer | Output tensor |
| --- | --- |
| RGB input | `3 × 66 × 200` |
| Conv2d(3, 16, kernel=5, stride=2, padding=2) + ReLU | `16 × 33 × 100` |
| Conv2d(16, 32, kernel=5, stride=2, padding=2) + ReLU | `32 × 17 × 50` |
| Conv2d(32, 64, kernel=3, stride=2, padding=1) + ReLU | `64 × 9 × 25` |
| AdaptiveAvgPool2d((3, 10)) | `64 × 3 × 10` |
| Flatten | `1920` |
| Linear(1920, 64) + ReLU | `64` |
| Linear(64, 1) | `1` |

![CNN architecture](../assets/cnn_architecture.svg)

## 4. Optimization and evaluation

- **Objective:** supervised regression of the steering-angle label.
- **Optimizer:** Adam, learning rate `0.001`.
- **Batch size:** `32`.
- **Training loss:** mean squared error, `MSE = mean((y_hat - y)^2)`.
- **Model selection:** lowest validation mean absolute error, `MAE = mean(abs(y_hat - y))`.
- **Final evaluation:** held-out test set, after model selection.

**Preliminary single-epoch local run:** training MSE = **747.0706**, validation MAE = **7.8676**. The constant-zero prediction has validation MAE = **6.1729**, so this first checkpoint **does not outperform** that reference. The initial abnormally low MAE seen during development was traced to a missing validation iteration and is excluded.

The Kaggle multi-epoch experiment is underway; its results are not presented as completed evidence.

## 5. Runtime note

The original image loader decodes and preprocesses source JPEG images for each epoch. The Kaggle workflow is being tested with a cache of the **same preprocessed `float32` tensors**, avoiding repeated JPEG decoding. The cache is an I/O optimization, not an architectural modification. Actual speed and equivalence checks should be recorded alongside future results.

The dataset, cached tensors, trained weights, and large generated outputs are not stored in this repository.
