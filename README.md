# Autonomous Vision-Based Steering Angle Estimation

A Digital Image Processing study on predicting a continuous steering-angle label from a single forward-facing road image. The project examines how image preprocessing affects CNN-based regression.

## Method overview

[Preprocessing pipeline (Overleaf/TikZ source)](docs/figures/preprocessing_pipeline.tex)

**Baseline:** crop the upper 25% of each frame, resize the remaining road region to **200 × 66**, and feed the RGB tensor to a compact CNN. Gamma correction, Gaussian filtering, and unsharp masking are considered as separate preprocessing experiments—not as simultaneous default operations.

## CNN architecture

The CNN architecture was drawn locally using PlotNeuralNet and LaTeX. Its **original** figure is at `outputs/cnn_architecture.pdf` in the project folder; the exact file has not yet been added to this repository. See the [original figure-generation script](scripts/visualize_model_paper.py).

Three convolutional layers (16, 32, 64 channels) extract image features. Adaptive average pooling and a two-layer regression head produce one steering-angle estimate.

## Data and evaluation

| Item | Configuration |
| --- | --- |
| Dataset | [SullyChen driving dataset](https://github.com/SullyChen/driving-datasets) |
| Labeled frames | 63,825 |
| Train / validation / test | 44,677 / 9,474 / 9,474 |
| Split | Chronological, with a 100-frame exclusion gap at each boundary |
| Training | PyTorch · Adam (lr = 0.001) · MSE loss |
| Primary metric | Mean Absolute Error (MAE) |

The objective is to compare preprocessing variants under the same data split and model configuration. See [Methodology](docs/methodology.md) for implementation details and the preliminary baseline.

## Repository status

Research implementation in progress. The tracked code currently includes data inspection and ROI cropping; the CNN, training code, and preprocessing variants developed locally are not yet synchronized with this repository. Dataset images, caches, and model checkpoints are intentionally excluded from version control.

**Project:** Digital Image Processing · Ho Chi Minh City University of Technology and Education
