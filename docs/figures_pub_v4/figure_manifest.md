# Publication figures v4

Current set, used by the [README](../../README.md) and the [methodology](../methodology.md). It replaces [v3](../figures_pub_v3/figure_manifest.md), which is preserved unchanged with all earlier folders. Scientific baseline: commit `d1636b0`.

[Design review and inventory](design_review.md) · [Verification log](evidence/verification.txt) · [160 mm sheet](qa/contact_160mm.png) · [Grayscale](qa/contact_160mm_gray.png) · [89 mm sheet](qa/contact_89mm.png) · [CNN comparison](qa/cnn_comparison.png) · [v3 against v4](qa/before_after.png)

## Build

```bash
docs/figures_pub_v4/build.sh          # verify, compile, export, QA sheets
docs/figures_pub_v4/build.sh cnn      # one figure
```

Needs `pdflatex` with TikZ, PGFPlots, `sfmath` and `helvet` (TeX Live or MiKTeX), poppler (`pdftocairo`, `pdftoppm`) and Python 3 with NumPy and OpenCV. On Windows, run it from Git Bash. Masters use paths relative to the repository root, so call `pdflatex` from there when compiling by hand. Each figure exports to PDF, SVG with outlined text and a 400 dpi PNG. Python verifies evidence and exports rasters and tables. It places nothing. Every layout is TikZ or PGFPlots source.

Shared source: [style.tex](style.tex) (type, colors, lines) and [plots.tex](plots.tex) (axes). Figures are drawn about 170 mm wide with 8 pt and 7 pt Helvetica.

## Figures

| Figure | Scientific purpose | Master and tool | Input data | Exports |
|---|---|---|---|---|
| CNN | Architecture of NvidiaSobelCNN | [cnn.tex](cnn/cnn.tex), TikZ | `src/model.py`, `best_model.pth`, frame 011290 | [PDF](cnn/cnn.pdf) [SVG](cnn/cnn.svg) [PNG](cnn/cnn.png) |
| System | Closed loop and where speed enters it | [system.tex](system/system.tex), TikZ + PGFPlots | `drive.py`, [speed_knots.csv](evidence/speed_knots.csv) | [PDF](system/system.pdf) [SVG](system/system.svg) [PNG](system/system.png) |
| Sobel | Preprocessing and the fourth input channel | [sobel.tex](sobel/sobel.tex), TikZ | `docs/figures/samples/011290.jpg` | [PDF](sobel/sobel.pdf) [SVG](sobel/sobel.svg) [PNG](sobel/sobel.png) |
| Recovery | How camera offset and augmentation change the target | [recovery.tex](recovery/recovery.tex), TikZ | camera triplet and `recording.csv` in `docs/figures/samples/` | [PDF](recovery/recovery.pdf) [SVG](recovery/recovery.svg) [PNG](recovery/recovery.png) |
| Split | Temporal partition and views per row | [split.tex](split/split.tex), TikZ | `experiments/steer-train.ipynb` | [PDF](split/split.pdf) [SVG](split/split.svg) [PNG](split/split.png) |
| Training | Why epoch 17 was selected | [training.tex](training/training.tex), PGFPlots | `simulator_experiments/nvidia_sobel_recovery/history.csv`, read directly | [PDF](training/training.pdf) [SVG](training/training.svg) [PNG](training/training.png) |
| Validation | Four configurations on three errors | [validation.tex](validation/validation.tex), PGFPlots | [validation.csv](evidence/validation.csv), from four `history.csv` files | [PDF](validation/validation.pdf) [SVG](validation/validation.svg) [PNG](validation/validation.png) |
| SullyChen | Seed-paired changes | [sullychen.tex](sullychen/sullychen.tex), PGFPlots | [paired_sharpening.csv](evidence/paired_sharpening.csv), [paired_activation.csv](evidence/paired_activation.csv), from 16 `steering-dip/*/history.csv` files | [PDF](sullychen/sullychen.pdf) [SVG](sullychen/sullychen.svg) [PNG](sullychen/sullychen.png) |
| Simulator | Qualitative closed-loop frames | [simulator.tex](simulator/simulator.tex), TikZ | frames 031970, 033850, 011290, 022570 | [PDF](simulator/simulator.pdf) [SVG](simulator/simulator.svg) [PNG](simulator/simulator.png) |
| Segmentation | Archived approach, supplement only | [segmentation.tex](segmentation/segmentation.tex), TikZ | `road-` and `overlay-` 000430 and 000780 | [PDF](segmentation/segmentation.pdf) [SVG](segmentation/segmentation.svg) [PNG](segmentation/segmentation.png) |

Unselected CNN concepts stay editable: [concept_b.tex](cnn/concept_b.tex) uses an unmodified copy of PlotNeuralNet's `Box.sty` ([MIT license](cnn/plotneuralnet/LICENSE), commit `e96bc85`), and [concept_c.tex](cnn/concept_c.tex) is plain TikZ. NN-SVG was not used.

## Caption drafts

**CNN.** *NvidiaSobelCNN. A fixed branch converts the RGB input to grayscale (Y = 0.299R + 0.587G + 0.114B), applies two 3 × 3 Sobel kernels divided by four with replicated borders, and clips the gradient magnitude to give E. RGB reaches the concatenation unchanged. Each rectangle in the encoder is one feature map, and photographs, maps and receptive-field squares share one pixel scale. Dimensions are C × H × W. The convolutions use no padding and no pooling. Lengths in the regression head are proportional to the number of units, and the 64 divisions of the flattened vector are the conv5 maps. The output layer is linear.* The R, G and B planes are the real channels of frame 011290 under a fixed tint. No learned activations are shown.

**System.** *Closed-loop inference. Only the camera frame enters the network. The magnitude of the clipped steering command sets a target speed by linear interpolation between eight knots with a 30 mph ceiling. An inference time of at least 100 ms or a telemetry gap of at least 130 ms caps the target at 13 mph for two seconds. Increases in the target are limited to 5 mph/s, and decreases apply at once. Throttle is 0.25 (v\* − v) clipped to [−1, 1], where negative values brake. The STUCK monitor watches speed and throttle, and only prints a warning and sets a log flag.* 30 mph is a controller target, not a measured or sustained speed.

**Sobel.** *Preprocessing of Mountain Track frame 011290. The panels share one width, so their heights show the crop and the resize. (d, e) Absolute Sobel responses to the grayscale image, with the kernels at right. (f) Magnitude E = min(1, √(Gx² + Gy²)). Panels d to f use one linear scale from 0 to 1. The channel responds to lane markings and road edges and also to vegetation, so it is not a road classifier.*

**Recovery.** *Training targets for one recorded Lake Track triplet. Scales span ±0.4 with zero at the center tick. (a) Side cameras receive +0.20 and −0.20. (b) During training, a center view is shifted with probability 0.7 by an integer Δx drawn from [−16, 16] px, which adds 0.01Δx to the target. Any view is reflected with probability 0.5. Targets are clipped to [−1, 1]. Brackets mark the 14 replicated border columns. A horizontal shift does not reproduce the perspective or occlusion of a displaced camera.*

**Split.** *Partition of the public simulator recordings. (a) Each track is cut into 20 consecutive blocks. Block widths are schematic. (b) Thirty rows are discarded at each end of every block before rows below 1 mph are removed. (c) A training row supplies three camera views and a held-out row only the center view.* Row counts are omitted because the public driving logs are not in the repository.

**Training.** *NvidiaSobelCNN training history, unsmoothed. (a) Smooth L1 loss (β = 0.1). (b) Validation MAE. Balanced MAE is the mean of the straight (|y| < 0.10) and turn errors and selects the checkpoint. Its minimum, 0.21414, falls at epoch 17. Seven epochs without improvement ended training at epoch 24. Neither vertical axis starts at zero.*

**Validation.** *Validation MAE at the epoch with the lowest balanced MAE in each run. Filled markers are the lowest value in a panel. The panels cover different ranges at the same scale. Each configuration is a single run, and the runs differ in architecture, initialization and training length, so the figure does not isolate the effect of Sobel or of recovery augmentation.*

**SullyChen.** *Lowest validation MAE for paired seeds, with Δ the modified minus the reference run. (a) Unsharp masking at a 25% crop: two of four seeds improve, 10.51 ± 0.22 to 10.48 ± 0.28. (b) Leaky ReLU in place of ReLU in the regressor at a 40% crop: three of four improve, 10.67 ± 1.57 to 9.68 ± 0.31, with most of the change from seed 42.* Values are mean ± sample SD over four seeds.

**Simulator.** *Recorded closed-loop frames from Lake Track (031970, 033850) and Mountain Track (011290, 022570).* Qualitative evidence only: laps, interventions and achieved speed are not recorded for these frames.

**Segmentation.** *Archived road estimates that are not part of the deployed controller. Green marks road candidates, yellow the estimated right boundary and cyan the inferred center. The overlays are historical output, not ground truth.*
