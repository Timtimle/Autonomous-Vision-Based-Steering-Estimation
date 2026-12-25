# Publication figures and evidence

[Overview](../../README.md) · [Protocol](../methodology.md) · [Word proof](qa/contact-160.png) · [Grayscale](qa/contact-gray.png)

The [base revision](https://github.com/Timtimle/Autonomous-Vision-Based-Steering-Estimation/commit/e0b85cb4aef3412e1eff1eb136fd527765f88860) was e0b85cb4aef3412e1eff1eb136fd527765f88860. The initial git status on main showed no tracked changes and three untracked entries (drive_perf_test.py, logs/ and rename_research_commits.sh). The isolated clone was clean. Fetch confirmed the same origin/main and work proceeded on figures-publication-redesign. All legacy files were retained.

## Rebuild

Run from the repository root. The tested figure environment used CPython 3.11, Arial and PyTorch 2.7.1+cu118 on CPU. In a fresh figure environment, an equivalent CPU installation is available with these commands.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.1.2 opencv-python==4.11.0.86 matplotlib==3.9.2 pillow==11.0.0 pymupdf==1.26.5 resvg-py==0.6.0
python -m scripts.build_publication_figures
python -m scripts.qa_publication_figures
```

[Editable layouts](../../scripts/build_publication_figures.py) use [shared typography and export settings](../../scripts/figure_style.py). [Evidence checks](../../scripts/figure_evidence.py) read the reviewed notebook definitions, camera frames, histories, checkpoint and controller. A change to the notebook or controller stops the build for review. The code runs only the needed definitions, without loading a training cache, starting the server or updating model weights.

[QA](../../scripts/qa_publication_figures.py) compares local outputs to a clean rebuild in the same environment. Run the build first when changing environments. Font substitution (Liberation Sans or DejaVu Sans), renderer versions and platform differences may change bytes. Use `--proofs PATH` on the QA command to retain all individual PDF and SVG renders. The four contact sheets are always saved. Use `--figures-only` before integrating changes into Markdown.

## Changes and evidence by figure

The previous stems below are relative to [docs/figures](../figures/). Image panels came from [image_panels.py](../../scripts/image_panels.py) and plots from [plot_results.py](../../scripts/plot_results.py), called by [research_figures.py](../../scripts/research_figures.py). New names link to all three formats. Each row passed numerical or source checks as applicable, export QA and visual review, subject to the limits stated below.

| ID and previous master | New exports | Evidence, operation and reason for change |
|---|---|---|
| 1 · simulator.pdf/png | [PDF](simulator.pdf) · [SVG](simulator.svg) · [PNG](simulator.png) | Real images. frames() displays four committed JPEGs at native aspect, grouped by track to separate scene examples from driving outcomes. |
| 2 · system.tex/pdf/png | [PDF](system.pdf) · [SVG](system.svg) · [PNG](system.png) | Schematic. system() uses the live interpolation arrays from [telemetry](../../drive.py), separates measured speed and depicts both limits omitted from the previous drawing. |
| 3 · features.pdf/png | [PDF](features.pdf) · [SVG](features.svg) · [PNG](features.png) | Image and calculation. features() recomputes the crop, RGB and gradients from 011290.jpg and verifies the Conv1 input. Adds the grayscale equation and common display scale. |
| 4 · recovery.pdf/png | [PDF](recovery.pdf) · [SVG](recovery.svg) · [PNG](recovery.png) | Images and labels. recovery() executes RecoveryDataset on a saved triplet to distinguish physical side views from translated examples. |
| 5 · nvidia_sobel_cnn.py/tex/pdf/png | [PDF](architecture.pdf) · [SVG](architecture.svg) · [PNG](architecture.png) | Schematic with measured shapes. architecture() replaces [PlotNeuralNet](../figures/nvidia_sobel_cnn.py) geometry with the actual computation order and per-layer counts. |
| 6 · previously text only | [PDF](split.pdf) · [SVG](split.svg) · [PNG](split.png) | Protocol schematic. partitions() walks the notebook block assignments and counts blocks. Public row totals **NOT VERIFIED**. |
| 7 · training.svg/pdf/png | [PDF](training.pdf) · [SVG](training.svg) · [PNG](training.png) | Empirical. training() displays every logged epoch and recomputes selection. Distinct markers and dashes survive grayscale. |
| 8 · validation_comparison.svg/pdf/png | [PDF](validation.pdf) · [SVG](validation.svg) · [PNG](validation.png) | Empirical. validation() selects per-run rows and adds the balanced score, separate dot scales and exact five-place labels. |
| S · sullychen_ablation.svg/pdf/png | [PDF](sullychen.pdf) · [SVG](sullychen.svg) · [PNG](sullychen.png) | Empirical. paired() connects within-seed observations and adds sample SDs. Row positions preserve seed identity. |
| H · segmentation.pdf/png | [PDF](segmentation.pdf) · [SVG](segmentation.svg) · [PNG](segmentation.png) | Historical artifact. frames(True) displays the archived overlay alongside each input. Explicit historical labeling prevents confusion with deployment. |

## Captions

**1 · Simulator scenes.** Frames 031970 and 033850 show a Lake approach and shoreline. Frames 011290 and 022570 show a Mountain descent and a shaded bend. These representative frames from the NVIDIA recovery diagnostics illustrate conditions seen in closed loop. They cannot establish lap completion or the absence of intervention.

**2 · Control cycle.** In drive.py, the camera path preserves RGB in parallel with fixed edge construction. The clipped network prediction supplies steering and its magnitude sets the interpolated speed target. A lag cap and rise limit precede proportional speed control. Measured speed affects throttle. Both commands return to the simulator. The target is a command, not a speed measurement.

**3 · Image processing.** Mountain frame 011290 supplies the region below the dashed boundary, its resized RGB representation and the two absolute Sobel components. The gradient panels share the range [0, 1]. The displayed magnitude equals the fourth channel entering Conv1 before rendering. Edges also occur in vegetation and shadows.

**4 · Training targets.** The three synchronized Lake views show the effect of camera offsets on a recorded label of −0.15. The second row applies a 14 px left shift and then reflection to the center view, giving −0.29 and +0.29. Translation approximates recovery examples but cannot reproduce changes in perspective or occlusion.

**5 · Deployed regressor.** A CPU pass through NvidiaSobelCNN records each layer’s output and counts all trainable weights and biases. The fixed magnitude plane joins the preserved RGB planes. The encoder has five convolutions and no pooling. Three hidden dense layers precede an unconstrained scalar. Clipping occurs outside the network.

**6 · Public split protocol.** The split cell in steer-train assigns consecutive blocks independently by track, trims both ends and filters low speeds before expanding camera views. Each tile represents one block. Synchronised views remain together. Row counts require the two source logs.

**7 · Training trajectory.** The NVIDIA recovery history records Smooth L1 loss and validation errors on normalized steering. Epoch 17 minimizes Balanced MAE. Training loss fell further during seven epochs without a new validation minimum. The displayed series describe one run.

**8 · Recorded configurations.** Each simulator history contributes one row at minimum validation Balanced MAE. Custom Sobel records the lowest overall and balanced errors. Custom Sobel with recovery records the lowest turn error. Each column spans 0.02 with its own endpoints. The configurations differ in training and architecture, preventing a causal Sobel interpretation.

**S · Paired road-image experiments.** Each segment links minimum validation MAEs for one seed on the SullyChen scale. Unsharp masking lowers error for two seeds at 25% crop. Changing the regressor activation lowers error for three at 40% crop. Each panel uses its own horizontal scale. Means and sample SDs describe four seeds. Comparing control against the 40% LeakyReLU condition also changes crop.

**H · Historical road estimates.** Saved Mountain frames 000430 and 000780 appear above their archived diagnostics. The second estimate covers a much smaller visible region. These estimates have no ground-truth status and the deployed controller never consumes them.

## Numerical evidence

| Quantity | Primary evidence and check |
|---|---|
| Camera and convention | [predict](../../drive.py), [crop_road](../../src/dip/roi.py), [preprocess_image](../../src/dip/preprocess.py). All 11 sample JPEGs measure 320 × 160 px. The top fraction 0.25 gives zero-based rows 40–159. INTER_AREA yields 200 × 66 px. BGR becomes RGB and float32 values are divided by 255. |
| Edge plane | [SteeringCNNWithSobel.forward](../../src/model.py). Grayscale weights 0.299, 0.587, 0.114. Kx rows [−1,0,1], [−2,0,2], [−1,0,1] divided by 4. Ky is its transpose. The asterisk denotes PyTorch cross-correlation after one replicated pixel on every side. The square root of the sum of squared responses is clamped to [0,1]. Both RGB and E match the captured input exactly. |
| Network | [Source](../../src/model.py) · [weights](../../simulator_experiments/nvidia_sobel_recovery/best_model.pth) · [full accounting](../methodology.md#network-accounting). Strict CPU load, SHA-256 88d64738e209e229ba798838e7502209dc0586ba02cfabc9353821d2fb4f4c24. Hooks on every stage verify dimensions. Kernels 5,5,5,3,3 with strides 2,2,2,1,1 and no padding. ELU after all convolutions and hidden dense layers. 1,152 flattened, then 100, 50, 10 and 1. Biases included in 252,819 parameters. Fixed kernels are buffers. Frame 011290 yields −0.101942 before clipping. |
| Control | [telemetry](../../drive.py). The [eight knots](../../README.md#system-overview) are extracted from np.interp. The previous README gave six knots with 28, 22 and 15 mph at 0.05, 0.10 and 0.30. The code caps at 30 mph through 0.03, then interpolates. Inference ≥100 ms or gap ≥130 ms sets a 13 mph cap for 2 s. Subsequent increases ≤5 mph/s with elapsed time bounded to [0,0.25] s. Gain 0.25. Steering and throttle clipped to [−1,1]. |
| Monitoring | [drive.py](../../drive.py) logs time_s, frame, recv_fps, infer_ms, angle, steering, speed, target_speed, throttle and stuck. Print interval 150 frames, flush interval 100. Once speed has reached 2 mph, four seconds below 0.5 mph with throttle ≥0.95 triggers a warning. There is no reverse, collision avoidance, lane correction or automatic recovery. |
| Split and sampling | [Notebook](../../experiments/steer-train.ipynb), cells split, cameras, cache and sampling. 20 blocks per track, validation 3/10/17, test 5/12/19, training the remaining 14. Discard 30 rows per end, keep speed ≥1 mph. Three training views and one center view for evaluation. Multiply by 1.5 for original absolute label ≥0.1 and by 2 for center, normalize within track and sample with replacement using seed 42. |
| Augmentation | [recording.csv](../figures/samples/recording.csv) and notebook cameras/recovery. Left +0.20 and right −0.20 with clipping. Uniform integer shift −16…16 px with probability 0.7 for center, +0.01 per px, replicate borders. Independent flip probability 0.5, negate and clip to [−1,1]. The illustrative −14 px matches the legacy example and is fixed for replay. |
| Selection | Notebook evaluate, training, run and custom-recovery. Predictions clipped before error. Turn threshold uses absolute target ≥0.10. Balanced MAE = (straight MAE + turn MAE)/2. Strict improvement, seven misses or 30 epochs. Final run starts from scratch, seed 42, Adam 0.0001, batch 32, Smooth L1 β = 0.1. The separate Custom recovery function loads Custom Sobel, uses Adam 0.00003 and runs eight epochs. Its original call and independent run seeds are **NOT VERIFIED**. |

### Histories

The [simulator directory](../../simulator_experiments/) contains eight histories. The four self-recorded transfer and scratch configurations (pretrained, from_scratch and their _3cam variants) have a different protocol. The [public test scores](../../simulator_experiments/public_3cam_sobel/test_results.csv) cover the first two public variants only. All plotted simulator values come from the following validation histories. The selection rule is recomputed across every row.

| Run | Epoch / last | Overall | Turn | Balanced |
|---|---:|---:|---:|---:|
| [Custom RGB](../../simulator_experiments/public_3cam_scratch/history.csv) | 15 / 22 | 0.20395 | 0.30788 | 0.21961 |
| [Custom Sobel](../../simulator_experiments/public_3cam_sobel/history.csv) | 19 / 26 | 0.19681 | 0.30508 | 0.21312 |
| [Custom recovery](../../simulator_experiments/sobel_recovery/history.csv) | 7 / 8 | 0.20095 | 0.29506 | 0.21513 |
| [NVIDIA recovery](../../simulator_experiments/nvidia_sobel_recovery/history.csv) | 17 / 24 | 0.19933 | 0.29761 | 0.21414 |

For [steering-dip](../../steering-dip/), read each CONDITION_seedSEED/history.csv and minimize val_mae. The paired conditions control, unsharp, roi40 and roi40_leaky each contain seeds 42, 123, 2026 and 3407. Means and sample SDs use the unrounded minima and divisor n−1. The [protocol table](../methodology.md#segmented-split-and-preprocessing) lists individual observations. See [train_dip_multiseed.py](../../experiments/sullychen/train_dip_multiseed.py), [train_roi40_multiseed.py](../../experiments/sullychen/train_roi40_multiseed.py) and [train_leaky.py](../../experiments/sullychen/train_leaky.py). The gamma, gaussian, roi0 and roi25_leaky histories contain seed 42 alone and are excluded from pairing.

### Provenance and omissions

- All [sample files](../figures/samples/) entered Git at 441ab69. Byte comparisons matched 031970.jpg, 033850.jpg, 011290.jpg and 022570.jpg to local lane_samples/nvidia_sobel_recovery/. Track assignments follow image_panels.py. The road- and overlay- pairs match lane_samples/map2/ and lane_results/map2/ at 000430 and 000780. Exact overlay generator revision **NOT VERIFIED**. [Historical algorithms](../../src/dip/lane_detection.py) provide context only.
- The left, center and right JPEGs ending in _2026_12_19_23_45_43_128.jpg match the original Lake triplet. The local map1 driving log confirms row 599 (zero-based). Reproduction uses the committed label. This recording is separate from the public training logs.
- The two required public files track1data/track1data/driving_log.csv and track2data/track2data/driving_log.csv and a simulator split manifest are absent. Lake, Mountain, total, retained, expanded and zero-steering counts are **NOT VERIFIED**. The [historical table](../methodology.md#public-simulator-data) is retained with that warning. No proportional row chart was made. The six tracked manifests describe SullyChen alone. Recounted train/validation/test rows are 44,677/9,474/9,474 in [split](../../outputs/split/) and 43,301/8,150/9,474 in [split_segmented](../../outputs/split_segmented/).
- The [demo GIF](../figures/mountain_track.gif) remains an excerpt. Its complete source recording, repeated laps, sustained 30 mph laps and synchronized intervention logs are **NOT VERIFIED**. No trajectory, lap or success-rate chart was inferred. No recovery-model test score, controlled RGB PilotNet comparison or simulator error bars are available.
- The [historical Custom architecture](../figures/cnn_architecture.png) with pooling belongs to [visualize_model_paper.py](../../scripts/visualize_model_paper.py) and [outputs/cnn_architecture.tex](../../outputs/cnn_architecture.tex) plus its PDF. The [older filtering panel](../figures/dip_examples.png) and PDF display the preprocessed, gamma, gaussian and unsharp sample JPEGs in outputs/. Their original frame identity is **NOT VERIFIED**. The [preprocessing diagram](../figures/preprocessing_pipeline.tex) and PNG use preprocessing/frame-3500.jpg (matched to 07012018/data/3500.jpg), road-200x66.png and rgb-planes.png. All three remain historical illustrations of their original methods, outside the deployed series.

## Print review

The 164 mm masters use 8.5–9.6 pt sans-serif text. Use [160 mm](qa/contact-160.png) for the report or [183 mm](qa/contact-183.png) for a wide layout. The [89 mm](qa/contact-89.png) sheet is a reduction test. The dense plates need full width for publication-size text. [Grayscale](qa/contact-gray.png) preserves position, line styles, markers and printed labels. Historical overlay colors remain as recorded, so use the accompanying description in monochrome.

All ten PDFs and SVGs were rendered, and the PNG fallbacks were checked at 600 dpi. Source photos retain their original information content. QA checks embedded fonts, text bounds, overlaps, margin pixels, contrast, same-environment rebuilds and Markdown links. A visual comparison against the earlier figures checked reading order and label placement. No physical print proof was made.

Design references only include [Bojarski et al., figures 1–4](https://arxiv.org/abs/1604.07316), [Proceedings of the IEEE](https://proceedingsoftheieee.ieee.org/resources/guidelines-for-figures-and-tables/), [Nature figure specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) and [ACM DIS accessibility guidance](https://dis.acm.org/2023/creating-accessible-figures-and-tables/). The scientific content comes from this project.
