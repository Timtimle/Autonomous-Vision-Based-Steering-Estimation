# Methodology

## Data and metric

The `07012018` sequence pairs numbered JPEGs with a steering label and timestamp. The split script reads 63,825 nonempty records, sorts on the timestamp field as text, and computes boundaries as `int(0.70 * n)` and `int(0.85 * n)`. It assigns the first 44,677 rows to training, skips 100 rows, assigns 9,474 rows to validation, skips another 100, then assigns the last 9,474 rows to test. [Data source](https://github.com/SullyChen/driving-datasets#07012018-dataset) · [Split script](../scripts/split_data.py) · [Committed manifests](../outputs/split/)

Validation MAE is the arithmetic mean of the absolute difference between the prediction and the target over all 9,474 validation frames. Errors use the original dataset label scale. The steering unit has yet to be independently verified.

## Image formation and optional filters

For a frame of height `H`, the loader keeps rows `int(0.25 * H)` through `H - 1`. It uses OpenCV area interpolation to resize the crop to 200 pixels wide by 66 high, converts BGR to RGB, transposes to channels first and divides the float32 values by 255. [ROI implementation](../src/dip/roi.py) · [Dataset loader](../src/dataset.py) · [Pipeline diagram source](figures/preprocessing_pipeline.tex)

The following defaults belong to the standalone filter functions. The training loader calls only the crop-and-resize function. [Preprocessing implementation](../src/dip/preprocess.py)

| Operation | Implementation |
| :--- | :--- |
| Gamma correction | Scale each intensity to [0, 1], raise to the power 0.7 and rescale to an 8-bit value. |
| Gaussian filtering | Convolve with a normalized 5 × 5 Gaussian kernel with σ = 1.0. |
| Unsharp masking | Add the difference between the image and its Gaussian blur to the original. The default gain is 1.0 and the blur uses a 3 × 3 kernel with σ = 0.8. Clip the output to [0, 255]. |

## Network specification

Spatial tensor shapes below follow channels × height × width. [PyTorch model](../src/model.py) · [Original architecture PDF](../outputs/cnn_architecture.pdf) · [PlotNeuralNet source generator](../scripts/visualize_model_paper.py)

| Layer | Kernel, stride, padding | Output shape |
| :--- | :--- | :--- |
| RGB input | — | 3 × 66 × 200 |
| Convolution + ReLU | 5 × 5, 2, 2 | 16 × 33 × 100 |
| Convolution + ReLU | 5 × 5, 2, 2 | 32 × 17 × 50 |
| Convolution + ReLU | 3 × 3, 2, 1 | 64 × 9 × 25 |
| Adaptive average pooling | Target 3 × 10 | 64 × 3 × 10 |
| Flatten | — | 1,920 |
| Linear + ReLU | — | 64 |
| Linear | — | 1 |

## Training and evaluation

The local trainer uses shuffled training batches of 32, Adam at 0.001 and MSE loss for one epoch. It evaluates the full validation partition with gradients disabled, reports training MSE and validation MAE, and saves the best validation checkpoint for that invocation. The initial local run recorded a training MSE of 747.0706 and a validation MAE of 7.8676. [Local trainer](../scripts/train.py)

The historical Kaggle comparison used the baseline preprocessing, cached tensors and 20 epochs for each loss and seed. The weighted runs halved the relative weight for targets with magnitude at least 10, with approximate mean-weight normalization. The reported value for each run is its lowest epoch-level validation MAE. The three-seed mean gives equal weight to each run. A separate exploratory L1 run at seed 42 recorded 7.2848 validation MAE. [Three-seed comparison](../README.md#preliminary-validation-results)

Two constant predictors provide context. The training median of 1.51 gives validation MAE 6.0658. A constant zero gives 6.1729. Mean absolute target magnitude is 15.0691 on training and 6.1729 on validation. Scores from checkpoint selection on this segment cannot establish performance on a new drive.

## Figure reproduction

From the repository root, the following commands rebuild the two diagram PNGs with pdfLaTeX and Poppler. The preprocessing document uses the LaTeX standalone class, Latin Modern fonts and TikZ. The architecture command reads the project's committed PDF directly.

```bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=outputs docs/figures/preprocessing_pipeline.tex
pdftoppm -png -singlefile -r 320 -aa yes -aaVector yes outputs/preprocessing_pipeline.pdf docs/figures/preprocessing_pipeline
pdftoppm -png -singlefile -r 320 -aa yes -aaVector yes outputs/cnn_architecture.pdf docs/figures/cnn_architecture
```

To compile the [original architecture LaTeX](../outputs/cnn_architecture.tex), its relative import expects a sibling checkout named `PlotNeuralNet`. Run pdfLaTeX from the steering repository root. The DIP plate places four decoded 200 × 66 JPEGs in a two-by-two grid. Each panel uses fourfold nearest-neighbor enlargement in both dimensions. [Original project outputs](../outputs/)
