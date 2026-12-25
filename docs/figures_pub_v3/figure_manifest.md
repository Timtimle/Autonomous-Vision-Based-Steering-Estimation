# Publication figures · v3

[Design review](qa/review.md) · [Source audit](evidence/audit.md) · [Reference study](qa/reference_study.md) · [V2 diagnosis](qa/v2_visual_diagnosis.md) · [Rollback set](../figures_pub_v2/figure_manifest.md)

Every row replaces the corresponding v2 composition, linked by name. No subject was combined or retired. The question column gives the scientific purpose. A pass applies at 160–180 mm. See the review for smaller sizes. Scientific baseline ea7ae2f.

| V2 predecessor | Reader should see | V3 master and tool | Exports | QA |
|---|---|---|---|---|
| 1 [simulator](../figures_pub_v2/simulator/simulator.pdf) | how visibility differs across the two simulator tracks | [LaTeX + TikZ](simulator/simulator.tex) | [PDF](simulator/simulator.pdf) · [SVG](simulator/simulator.svg) · [PNG](simulator/simulator.png) | Pass |
| 2 [system](../figures_pub_v2/system/system.pdf) | how the camera controls steering while speed controls throttle | [TikZ + PGFPlots](system/system.tex) | [PDF](system/system.pdf) · [SVG](system/system.svg) · [PNG](system/system.png) | Pass |
| 3 [sobel](../figures_pub_v2/sobel/sobel.pdf) | which image information is retained in the fourth channel | [LaTeX + TikZ](sobel/sobel.tex) | [PDF](sobel/sobel.pdf) · [SVG](sobel/sobel.svg) · [PNG](sobel/sobel.png) | Pass |
| 4 [recovery](../figures_pub_v2/recovery/recovery.pdf) | how real camera offsets and synthetic transformations change the same label | [LaTeX + TikZ](recovery/recovery.tex) | [PDF](recovery/recovery.pdf) · [SVG](recovery/recovery.svg) · [PNG](recovery/recovery.png) | Pass |
| 5 [cnn](../figures_pub_v2/cnn/cnn.pdf) | how preserved colour joins a fixed edge plane before spatial contraction and steering regression | [LaTeX + TikZ](cnn/cnn.tex) | [PDF](cnn/cnn.pdf) · [SVG](cnn/cnn.svg) · [PNG](cnn/cnn.png) | Pass |
| 6 [split](../figures_pub_v2/split/split.pdf) | why a retained recording row yields three training views or one evaluation view | [LaTeX + TikZ](split/split.tex) | [PDF](split/split.pdf) · [SVG](split/split.svg) · [PNG](split/split.png) | Pass |
| 7 [training](../figures_pub_v2/training/training.pdf) | why the selected epoch precedes the end of training | [PGFPlots](training/training.tex) | [PDF](training/training.pdf) · [SVG](training/training.svg) · [PNG](training/training.png) | Pass |
| 8 [validation](../figures_pub_v2/validation/validation.pdf) | whether the same configuration minimizes all three validation errors | [PGFPlots](validation/validation.tex) | [PDF](validation/validation.pdf) · [SVG](validation/validation.svg) · [PNG](validation/validation.png) | Pass |
| 9 [sullychen](../figures_pub_v2/sullychen/sullychen.pdf) | whether the direction of the paired change is consistent across seeds | [PGFPlots](sullychen/sullychen.tex) | [PDF](sullychen/sullychen.pdf) · [SVG](sullychen/sullychen.svg) · [PNG](sullychen/sullychen.png) | Pass |
| 10 [segmentation](../figures_pub_v2/segmentation/segmentation.pdf) | how much of each historical frame received a road estimate | [LaTeX + TikZ](segmentation/segmentation.tex) | [PDF](segmentation/segmentation.pdf) · [SVG](segmentation/segmentation.svg) · [PNG](segmentation/segmentation.png) | Pass |

## Reproduce

Run from the repository root in PowerShell 7 with Tectonic 0.17, Python with NumPy, OpenCV and CPU PyTorch (versions in [trace.txt](evidence/trace.txt)), Node.js and npm.

~~~powershell
pwsh -NoProfile -File docs/figures_pub_v3/build.ps1
~~~

[Build](build.ps1) runs [verify.py](verify.py) with assertions enabled, then compiles the ten masters and sheets with Tectonic. [MuPDF](export.mjs) converts each PDF to self-contained SVG with outlined text and a 400 dpi PNG at native size. The evidence rasters retain their original detail. First use requires the Tectonic bundle, TeX Gyre Heros and npm access for mupdf 1.28.6. Shared [type and lines](style.tex) and [axes](plots.tex) are editable. Avoid changing paths relative to the checkout. Missing evidence or a failed verification stops the build. Python only checks evidence and extracts arrays, previews and tables.

For a single edit, run `tectonic --reruns 0 cnn/cnn.tex` inside this folder, then run `pwsh -NoProfile -File ./build.ps1 -SheetsOnly` with all ten PDFs present. Add `-Concepts` for the development comparison, which also needs pdftoppm, PlotNeuralNet Box.sty and resvg. See [concept settings](qa/review.md). Run the full build for evidence or shared style changes.

## Captions and evidence

The [audit](evidence/audit.md) details individual operations, code locations, controller limits and metric definitions. [Extraction functions](../../scripts/figure_evidence.py) check the source files and [verification](verify.py) records the values used below. Letters identify panels and ticks are scales. Each italicized paragraph is a caption draft.

### 1 · Simulator

*Representative closed-loop frames from Lake (a, b) and Mountain (c, d) illustrate differences in road visibility and lighting.*

The master inserts [committed JPEGs](../figures/samples/) 031970, 033850, 011290 and 022570 in reading order. Track labels follow the [sample provenance audit](../figures_pub/figure_manifest.md). Lap completion, interventions and synchronized telemetry are **NOT VERIFIED**.

### 2 · Control

*The camera drives steering. The magnitude of the bounded steering command sets a speed target. The simulator returns the next image and measured speed for feedback.*

[drive.py](../../drive.py), predict, telemetry and send_control, plus frame 011290. The [eight knots](evidence/speed.csv) give absolute steering and target mph. The 30 mph ceiling, conditional 13 mph cap, upward limit of 5 mph/s, gain 0.25 and both [−1, 1] clips are code settings. The monitor observes speed, throttle and elapsed time and only logs a warning. The diagram draws the throttle tap for brevity. Actual achieved speeds are **NOT VERIFIED**.

### 3 · Image processing

*In Mountain frame 011290 the dashed line marks the start of the crop. The signed derivatives use (G + 1)/2 for display. Their clipped norm supplies the fourth Conv1 plane. Road markings, shadows and vegetation all contribute edges.*

[Crop](../../src/dip/roi.py), [resize](../../src/dip/preprocess.py), [deployment](../../drive.py) and [model](../../src/model.py) produce the seven panels. [Float planes](evidence/planes.npz) precede 8-bit rounding. The zero midpoint applies only to the signed displays. No semantic edge labels are available.

### 4 · Recovery training

*The three simultaneous camera views receive labels +0.05, −0.15 and −0.35. A 14-pixel left shift of the centre crop changes the target to −0.29 and reflection gives +0.29. Two-dimensional translation approximates displacement without reproducing its perspective and occlusion effects.*

[recording.csv](../figures/samples/recording.csv) identifies all three JPEGs. [Training notebook](../../experiments/steer-train.ipynb) camera cell and RecoveryDataset define side corrections ±0.20, centre translation probability 0.7, integer dx from −16 through +16 and correction 0.01 dx. An independent 0.5 flip negates the target. Labels are bounded to [−1, 1]. [Recorded example](evidence/recovery.csv) uses fixed draws, giving −0.14 correction. Use in a particular minibatch is **NOT VERIFIED**.

### 5 · NvidiaSobelCNN

*RGB bypasses a fixed grayscale and Sobel calculation. Concatenating the clipped magnitude with RGB gives four input planes for five valid convolutions. The final 64 × 1 × 18 tensor supplies 1,152 features to three hidden layers and a scalar linear steering output.*

[Model](../../src/model.py), [weights](../../simulator_experiments/nvidia_sobel_recovery/best_model.pth), [layer trace](evidence/model_architecture.tsv) and [parameter accounting](evidence/audit.md) verify every dimension, kernel, stride and the 252,819 trainable parameters. Frame 011290 follows [predict](../../drive.py) with 25% top removal, width 200, height 66 and division by 255. Glyph widths and heights vary with the square roots of spatial dimensions, scaled independently. Exact labels are C × H × W. The glyphs convey resolution only. No hidden activations are depicted.

### 6 · Split

*The tracks use the same independent sequence of block roles. Each retained training row expands into three camera views. Evaluation uses one centre view. Block widths are schematic.*

The [notebook](../../experiments/steer-train.ipynb) split, cache and camera cells give [roles](evidence/split.csv) for blocks 0–19 per track. Validation uses 3, 10, 17 and test uses 5, 12, 19. The other 14 train. Remove 30 rows at each end, then keep speed ≥ 1 mph. Retained simulator row and image counts are **NOT VERIFIED** because the public driving logs are absent.

### 7 · Learning curves

*Balanced validation MAE reached 0.21414 at epoch 17. Training loss declined further over the next seven epochs without another balanced minimum.*

PGFPlots reads epoch, train_loss, turn_mae, balanced_mae and mae directly from all 24 rows of [history.csv](../../simulator_experiments/nvidia_sobel_recovery/history.csv). The [notebook](../../experiments/steer-train.ipynb) uses Smooth L1 and selects the minimum mean of straight and turn MAE. The epoch of the checkpoint bytes is independently **NOT VERIFIED**. No smoothing or intervals.

### 8 · Configurations

*At the selected epochs, Custom Sobel has the lowest overall and balanced validation MAE. Custom Sobel with recovery has the lowest turn MAE. Bold values mark the minima.*

[Full precision rows](evidence/validation.csv) give the twelve five-decimal entries and points. The experiment column names the directory containing history.csv under [simulator_experiments](../../simulator_experiments/), in display order at epochs 15, 19, 7 and 17. Selection uses the same balanced rule as figure 7. Configuration and training differences preclude a causal Sobel claim. Repeated-run uncertainty is **NOT VERIFIED**.

### 9 · SullyChen

*Each line joins minimum validation MAEs for one seed. Sharpening lowered error for two seeds at 25% crop. Leaky ReLU lowered it for three at 40%. The axes have different vertical ranges. Values below each condition are mean ± sample SD.*

[Pairs](evidence/paired.csv) are minima of val_mae in [steering-dip](../../steering-dip/)/{control,unsharp,roi40,roi40_leaky}_seed{42,123,2026,3407}/history.csv. [Left](evidence/crop25.csv), [right](evidence/crop40.csv) and [statistics](evidence/summary.csv) preserve precision before rounding to two decimals. [Training scripts](../../experiments/sullychen/) define the two crops and interventions. Original label units differ from simulator units. Byte-identical historical caches are **NOT VERIFIED**.

### 10 · Archived segmentation

*Original frames appear beside historical overlays. The estimated road covers much of the first view and a small region near the obstruction in the second. These estimates were excluded from deployment.*

[Samples](../figures/samples/) road- and overlay-000430.jpg and 000780.jpg are inserted directly. The numbers identify frames. [Historical algorithms](../../src/dip/lane_detection.py) give context and [drive.py](../../drive.py) defines deployed inputs. The exact generation revision and accuracy against ground truth are **NOT VERIFIED**.
