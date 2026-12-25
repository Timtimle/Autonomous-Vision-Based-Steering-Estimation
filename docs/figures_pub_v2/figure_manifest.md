# Steering estimation | Publication figures

Ten figures document the deployed model, data processing, evaluation and historical experiments. The scientific audit uses [revision 4e34ca4](https://github.com/Timtimle/Autonomous-Vision-Based-Steering-Estimation/tree/4e34ca49feb9f83fe189a82e98b2635ec49b5b91). Paths are relative to docs/figures_pub_v2 unless identified as repository paths.

[Review at 160 mm](qa/contact_160mm.png) · [89 mm](qa/contact_89mm.png) · [182 mm](qa/contact_182mm.png) · [Grayscale](qa/contact_grayscale.png) · [Design and QA](design_review.md) · [Git investigation](cnn_history_audit.md) · [Scientific audit](evidence/audit.md)

## Editable masters and exports

| ID | Subject | Authoring | Files | Rebuild PDF from this directory |
|---|---|---|---|---|
| 1 | simulator | LaTeX + TikZ | [TEX](simulator/simulator.tex) · [PDF](simulator/simulator.pdf) · [SVG](simulator/simulator.svg) · [PNG](simulator/simulator.png) | `tectonic --reruns 0 simulator/simulator.tex` |
| 2 | system | TikZ + PGFPlots | [TEX](system/system.tex) · [PDF](system/system.pdf) · [SVG](system/system.svg) · [PNG](system/system.png) | `tectonic --reruns 0 system/system.tex` |
| 3 | sobel | LaTeX + TikZ | [TEX](sobel/sobel.tex) · [PDF](sobel/sobel.pdf) · [SVG](sobel/sobel.svg) · [PNG](sobel/sobel.png) | `tectonic --reruns 0 sobel/sobel.tex` |
| 4 | recovery | LaTeX + TikZ | [TEX](recovery/recovery.tex) · [PDF](recovery/recovery.pdf) · [SVG](recovery/recovery.svg) · [PNG](recovery/recovery.png) | `tectonic --reruns 0 recovery/recovery.tex` |
| 5 | cnn | Custom TikZ | [TEX](cnn/cnn.tex) · [PDF](cnn/cnn.pdf) · [SVG](cnn/cnn.svg) · [PNG](cnn/cnn.png) | `tectonic --reruns 0 cnn/cnn.tex` |
| 6 | split | TikZ | [TEX](split/split.tex) · [PDF](split/split.pdf) · [SVG](split/split.svg) · [PNG](split/split.png) | `tectonic --reruns 0 split/split.tex` |
| 7 | training | PGFPlots | [TEX](training/training.tex) · [PDF](training/training.pdf) · [SVG](training/training.svg) · [PNG](training/training.png) | `tectonic --reruns 0 training/training.tex` |
| 8 | validation | PGFPlots | [TEX](validation/validation.tex) · [PDF](validation/validation.pdf) · [SVG](validation/validation.svg) · [PNG](validation/validation.png) | `tectonic --reruns 0 validation/validation.tex` |
| 9 | sullychen | PGFPlots | [TEX](sullychen/sullychen.tex) · [PDF](sullychen/sullychen.pdf) · [SVG](sullychen/sullychen.svg) · [PNG](sullychen/sullychen.png) | `tectonic --reruns 0 sullychen/sullychen.tex` |
| 10 | segmentation | LaTeX + TikZ | [TEX](segmentation/segmentation.tex) · [PDF](segmentation/segmentation.pdf) · [SVG](segmentation/segmentation.svg) · [PNG](segmentation/segmentation.png) | `tectonic --reruns 0 segmentation/segmentation.tex` |

## Reproduce

From the repository root in PowerShell 7, run

~~~powershell
Set-Location docs/figures_pub_v2
pwsh -NoProfile -File ./build.ps1
~~~

The script runs `python -X utf8 -B verify.py` for CPU verification and extraction, compiles each master above plus qa/contact_{89,160,182}mm.tex, then runs `node export.mjs`. After an individual PDF rebuild, use `pwsh -NoProfile -File ./build.ps1 -SheetsOnly` for all sheets and exports. Use a full build after changing evidence or shared styles. Keep the directory within this checkout. Dependencies include Python, NumPy, OpenCV, PyTorch, Tectonic, Node.js and npm. First use needs the Tectonic bundle and npm package mupdf@1.28.6. Build dependencies are local to qa/.build. Standard TeX packages include standalone, TikZ and PGFPlots 1.18. Shared styles live in [style.tex](style.tex) and [plots.tex](plots.tex). [sheet.tex](qa/sheet.tex) composes PDF proofs. SVG text is outlined for portability. Edit the TeX masters to change labels. PNGs use 400 dpi at native page size. Embedded images retain source detail.

## Captions and source mapping

**1 · Simulator scenes.** The first pair shows open lakeside views. A crest and a shadow partly obscure the road in the second pair. The frames document scene conditions only. Lap completion and interventions are **NOT VERIFIED**.

Evidence comes directly from [the committed samples](../figures/samples/) 031970, 033850, 011290 and 022570, in reading order. The identifiers are filename stems. They carry no timing or success information.

**2 · Closed-loop control.** A single camera image supplies the steering estimate. Its clipped magnitude sets the nominal speed target. Lag and target rise limits act before the proportional controller compares the target with the measured speed. Steering and signed throttle return to the simulator.

[drive.py](../../drive.py) defines predict, telemetry and send_control. The curve connects the actual interpolation knots in [speed.csv](evidence/speed.csv), with absolute steering on the horizontal axis. The miniature uses 011290. See the [controller audit](evidence/audit.md) for timing, logging and warning behavior.

**3 · Fixed edge construction.** The dashed line marks the first retained row in frame 011290. The resized RGB image supplies luminance for two signed Sobel derivatives. Their clipped Euclidean norm joins RGB as a fourth plane. Road paint, vegetation and shadows all produce responses.

[ROI](../../src/dip/roi.py) · [Preprocessing](../../src/dip/preprocess.py) · [Model](../../src/model.py) · [Unquantized arrays](evidence/planes.npz). Image labels use width × height. The frame, ROI, RGB, gray, gx, gy and edge PNGs in evidence/ are scientific intermediates. The two signed displays share a fixed range, without per-frame normalization.

**4 · Recovery targets.** With recorded steering −0.15, the synchronized left and right images receive +0.05 and −0.35. Shifting the center image left by 14 pixels produces −0.29. Reflection then gives +0.29. A translated image cannot reproduce changes of perspective or occlusion.

[One-row recording](../figures/samples/recording.csv) binds the three JPEGs. This example illustrates the [notebook](../../experiments/steer-train.ipynb) camera and recovery rules. The deterministic draw in [the verifier](verify.py) exercises the notebook class. Its inclusion in a specific training run is **NOT VERIFIED**. [Numeric labels](evidence/recovery.csv).

**5 · Deployed NvidiaSobelCNN.** A fixed Sobel branch augments the original RGB planes. Five valid convolutions with ELU contract the feature maps to 64 × 1 × 18. The resulting 1,152 features pass through three ELU hidden layers to a linear steering estimate. The network has 252,819 trainable parameters.

[Layer mapping](evidence/model_architecture.tsv) · [Runtime trace](evidence/trace.txt) · [Model](../../src/model.py) · [Checkpoint](../../simulator_experiments/nvidia_sobel_recovery/best_model.pth). Tensor labels give channels × height × width. The symbol s denotes stride. Geometry uses square-root spatial scaling and linear channel depth. The small RGB input comes from frame 011290.

**6 · Public simulator partitioning.** Each track is divided independently into consecutive blocks. Trimming and speed filtering precede camera expansion. Only training rows supply side views. Each block occupies one position in the sequence. The trimming diagram is schematic.

The split, cameras and cache cells of [steer-train](../../experiments/steer-train.ipynb) determine [block roles](evidence/split.csv). Block counts do not specify retained row fractions. Public simulator row totals are **NOT VERIFIED**.

**7 · Training trajectory.** The NVIDIA recovery run reached its minimum balanced validation MAE of 0.21414 at epoch 17. Training loss continued to fall overall during seven subsequent epochs without a new minimum. The dashed line identifies the selection epoch under the recorded rule.

PGFPlots reads all 24 rows of [the original history](../../simulator_experiments/nvidia_sobel_recovery/history.csv) directly. No smoothing or interpolation beyond straight segments. Loss and MAE use separate axes. The state dictionary carries no independently verifiable epoch stamp.

**8 · Validation across configurations.** At each run’s best balanced epoch, Custom Sobel has the lowest overall and balanced MAE. Custom Sobel with recovery has the lowest turn MAE. Architecture and training procedure vary across these observations, so the comparison cannot isolate a Sobel effect.

[Selected rows](evidence/validation.csv) reference four [experiment folders](../../simulator_experiments/), each with history.csv. Shared axis spans have different origins. Diamonds indicate column minima. Ticks are plotting limits around the data. Uncertainty estimates and comparable recovery test scores are **NOT VERIFIED**.

**9 · SullyChen seed pairs.** Each segment connects minimum validation errors for a shared seed. Unsharp masking improves two of four runs at the 25% crop. At a 40% crop, the Leaky ReLU regressor improves three of four runs. Horizontal scales differ.

[All pairs](evidence/paired.csv) · [Sharpening](evidence/sharpen.csv) · [Activation](evidence/activation.csv). Each value is the minimum val_mae of [steering-dip](../../steering-dip/)/{control,unsharp,roi40,roi40_leaky}_seed{42,123,2026,3407}/history.csv. Raw label units are kept separate from normalized simulator steering.

**10 · Historical road estimates.** Each original view is paired with its archived overlay below. The estimated region extends across much of the visible road in 000430 and occupies a narrow patch beside the obstruction in 000780. The deployed regressor uses neither overlay.

[Samples](../figures/samples/) road- and overlay-000430/000780.jpg supply the image pairs. [Historical module](../../src/dip/lane_detection.py) and [deployment](../../drive.py) establish the separation. Exact overlay-producing revision and ground-truth accuracy are **NOT VERIFIED**. Retain as an optional historical appendix figure.
