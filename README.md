# Autonomous Vision-Based Steering Angle Estimation

*Digital Image Processing · Ho Chi Minh City University of Technology and Education*

This study estimates a continuous steering angle from a single forward-facing road image. A compact convolutional neural network (CNN) uses a cropped road region as input. On one validation segment, weighting the training loss reduced mean absolute error (MAE) from 6.8524 to 6.5288 across three seeds. A constant prediction equal to the training median achieved a lower MAE of 6.0658.

## Research objective and preprocessing

The research question is whether changes in image brightness, smoothing or edge contrast improve steering estimates when the network and data split are held fixed. The experiments reported here establish a reference using the same unfiltered road crop for both training losses. The three image filters are available for separate comparisons.

![Six-stage baseline from camera frame through road crop, resize, RGB tensor and SteeringCNN to a scalar steering estimate.](docs/figures/preprocessing_pipeline.png)

**Figure 1. Baseline preprocessing.** The loader removes the upper 25% of the frame, resizes the remainder to 200 × 66 pixels using area interpolation, converts BGR to RGB and scales the channels to the interval [0, 1]. Tensor dimensions are given as channels × height × width. [TikZ source](docs/figures/preprocessing_pipeline.tex) · [Dataset loader](src/dataset.py)

### Digital image processing examples

![Two-by-two grid of the same road crop. Gamma correction brightens shaded pavement, Gaussian filtering softens lane markings, and unsharp masking increases edge contrast.](docs/figures/dip_examples.png)

**Figure 2. Effect of each operation on one road frame.** Compare the shaded pavement and the right-hand lane marking across panels. Each 200 × 66 project output is enlarged by the same factor using nearest-neighbor sampling. The original JPEGs are available individually. [Baseline](outputs/preprocessed_sample.jpg) · [gamma](outputs/gamma_sample.jpg) · [Gaussian](outputs/gaussian_sample.jpg) · [unsharp](outputs/unsharp_sample.jpg)

## CNN architecture

![Original PlotNeuralNet diagram showing RGB input, three convolutional stages, adaptive average pooling, a 64-unit hidden layer and one output.](docs/figures/cnn_architecture.png)

**Figure 3. SteeringCNN.** Three stride-2 convolutions use 5 × 5, 5 × 5 and 3 × 3 kernels with 16, 32 and 64 output channels. Adaptive average pooling produces a 64 × 3 × 10 tensor. The regression head maps its 1,920 features through 64 hidden units to one steering label. Each convolution and the hidden dense layer use ReLU. [Original PDF](outputs/cnn_architecture.pdf) · [Original LaTeX](outputs/cnn_architecture.tex) · [Model definition](src/model.py)

## Dataset and experimental protocol

The `07012018` sequence contains 63,825 labeled frames. The split script sorts records by their timestamp strings, places boundaries at 70% and 85%, and excludes the first 100 frames after each boundary. This leaves 63,625 frames for training and evaluation. [SullyChen driving dataset](https://github.com/SullyChen/driving-datasets#07012018-dataset) · [Split implementation](scripts/split_data.py)

| Training | Validation | Held-out test | Excluded |
| ---: | ---: | ---: | ---: |
| 44,677 | 9,474 | 9,474 | 200 |

The Kaggle runs used cached baseline tensors, Adam with a learning rate of 0.001, batches of 32 and 20 epochs. Each run retained the epoch with the lowest validation MAE. Weighted MSE gave examples with an absolute steering label of 10 or more half the weight of other examples. Both losses were evaluated with the same unweighted MAE in dataset label units.

## Preliminary validation results

| Training loss | Seed 42 | Seed 123 | Seed 2026 | Mean validation MAE ↓ |
| :--- | ---: | ---: | ---: | ---: |
| MSE | 5.9640 | 7.6926 | 6.9005 | 6.8524 |
| Weighted MSE | 6.4829 | 6.9642 | 6.1392 | 6.5288 |

**Constant reference.** Predicting the training median (1.51) for every validation frame gives an MAE of **6.0658**. Weighting reduced error for seeds 123 and 2026. Only the seed-42 MSE run beat the constant reference. All scores above use the validation partition.

## Reproducing the local baseline

Place the `07012018` dataset under `DataSet/07012018/`, with `data.txt` and the `data/` directory of numbered JPEGs side by side. Run these commands in a Python environment from the repository root.

```bash
python -m pip install torch numpy opencv-python
python -m scripts.split_data
python -m scripts.train
```

The split command regenerates the three CSVs in `outputs/split/` and can be skipped when using the committed partitions. The trainer runs **one epoch of MSE**, selects CUDA when available and writes the checkpoint to `output/best_model.pth`. Running it replaces the checkpoint at that path. The reported three-seed comparison used a separate Kaggle runner. [Training script](scripts/train.py) · [Detailed methodology](docs/methodology.md)

## Repository structure

| Location | Contents |
| :--- | :--- |
| [`src/`](src/) | Road crop and filters, dataset loader and CNN |
| [`scripts/`](scripts/) | Dataset inspection, partitioning, training and figure generation |
| [`outputs/`](outputs/) | Split manifests, original sample images and PlotNeuralNet exports |
| [`output/`](output/) | Local model checkpoint |
| [`docs/`](docs/) | Methodology, figure sources and README-ready images |

## Limitations and ongoing work

The distribution of steering labels changes across the split. Frames with an absolute label of at least 10 account for 38.6% of training examples and 6.7% of validation examples. The three seeds measure variation on this one segment. Performance on independent drives and on the held-out test partition remains unreported.

A dropout comparison is in progress. The effect of each preprocessing filter on prediction error also remains open.
