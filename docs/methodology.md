# Experimental protocol and evidence

[Project overview](../README.md) · [Network accounting](#network-accounting) · [Reproduction](#reproduction) · [Figure sources](figures_pub_v4/figure_manifest.md) · [Scientific audit](figures_pub_v3/evidence/audit.md)

The real-road experiments predict labels on the SullyChen scale. The simulator uses normalized steering commands. Within each section, a history row contains measurements at one epoch. Validation selects the checkpoint and any available test scores are reported separately.

## Real-world steering estimation

### Chronological baseline

The initial `SteeringCNN` used 16, 32 and 64 channels, ReLU activations and adaptive average pooling to 64 × 3 × 10. A 64-unit hidden layer mapped 1,920 flattened features to a scalar through a final linear layer. The archived figures document that configuration. [Model](../src/model.py) · [PlotNeuralNet source](../scripts/visualize_model_paper.py) · [Original PDF](../outputs/cnn_architecture.pdf) · [Original TikZ](../outputs/cnn_architecture.tex)

![The historical three-convolution Custom CNN with pooling.](figures/cnn_architecture.png)

*Historical Custom CNN. Pooling and the 64-unit head belong to this baseline.*

The 07012018 sequence has 63,825 labeled images. The first split sorted timestamp strings, placed boundaries at 70% and 85% and discarded 100 frames after each boundary. It retained 44,677 training, 9,474 validation and 9,474 test records. The fraction with absolute labels of at least 10 fell from 38.6% in training to 6.7% in validation. Predicting the training median of 1.51 gives validation MAE 6.0658. [Dataset](https://github.com/SullyChen/driving-datasets#07012018-dataset) · [Chronological split](../scripts/split_data.py) · [Manifests](../outputs/split/)

| Historical loss | Seed 42 | Seed 123 | Seed 2026 | Mean validation MAE |
|---|---:|---:|---:|---:|
| MSE | 5.9640 | 7.6926 | 6.9005 | 6.8524 |
| Weighted MSE | 6.4829 | 6.9642 | 6.1392 | 6.5288 |

The historical comparison halved the relative loss weight at target magnitudes ≥10. The evaluator preserves these reference scores. Re-evaluation requires the original six checkpoints. The later paired dropout runner uses the same chronological rows. [Reference values](../experiments/evaluate_checkpoints.py) · [Paired protocol](../experiments/KAGGLE.md)

### Segmented split and preprocessing

The second protocol divides the original training and validation sequences into blocks of up to 500 frames. A seeded search over 10,000 assignments balances absolute targets in four bins with boundaries at 2, 10 and 30. It discards 50 frames on each side of a change in assignment within a sequence. This leaves 43,301 training and 8,150 validation frames and retains the original 9,474 test frames. The training median of 1.21 gives validation MAE 12.8582. The fraction at magnitude ≥10 is now 32.9% in training and 33.2% in validation. All 24 examples at magnitude ≥270 fall in validation, illustrating the remaining tail mismatch. [Segmented split](../scripts/split_data_by_segment.py) · [Manifests](../outputs/split_segmented/)

![Archived examples of crop and resize, gamma correction, Gaussian smoothing and unsharp masking.](figures/dip_examples.png)

*Historical filter comparison. The four saved images illustrate the operations. The run settings below come from the training scripts.* [Baseline](../outputs/preprocessed_sample.jpg) · [Gamma](../outputs/gamma_sample.jpg) · [Gaussian](../outputs/gaussian_sample.jpg) · [Unsharp](../outputs/unsharp_sample.jpg)

The archived training scripts use Huber loss (δ = 10), Adam at 0.001, batches of 32 and up to 20 epochs. They allow early stopping after eight consecutive misses from epoch 12 onward. Each entry below is the lowest validation MAE in its own CSV. Means and sample standard deviations use unrounded values. ROI25 and ROI40 remove 25% and 40% from the top. LeakyReLU with slope 0.01 replaces only the hidden regressor activation. [Training and evaluation scripts](../experiments/sullychen/) · [All 20 histories](../steering-dip/)

| Crop and variant | 42 | 123 | 2026 | 3407 | Mean ± SD |
|---|---:|---:|---:|---:|---:|
| ROI25 control | 10.6965 | 10.6627 | 10.2174 | 10.4483 | 10.5062 ± 0.2217 |
| ROI25 unsharp | 10.4652 | 10.1038 | 10.7906 | 10.5406 | 10.4751 ± 0.2839 |
| ROI40 ReLU | 12.9653 | 10.2961 | 10.0229 | 9.4128 | 10.6743 ± 1.5714 |
| ROI40 LeakyReLU | 9.9615 | 9.7231 | 9.2440 | 9.8073 | 9.6840 ± 0.3095 |

| Additional seed-42 condition | Validation MAE |
|---|---:|
| [No crop](../steering-dip/roi0_seed42/history.csv) | 11.3074 |
| [ROI25 gamma, exponent 0.8](../steering-dip/gamma_seed42/history.csv) | 11.3579 |
| [ROI25 Gaussian, 5 × 5, σ = 1](../steering-dip/gaussian_seed42/history.csv) | 11.4398 |
| [ROI25 LeakyReLU](../steering-dip/roi25_leaky_seed42/history.csv) | 10.8884 |

Unsharp masking improved two seeds and worsened two. Its gain was 1.0 with a 3 × 3 blur and σ = 0.8. The gamma experiment explicitly sets 0.8 while the standalone function defaults to 0.7. Comparing ROI25 control with ROI40 LeakyReLU changes both crop and activation. At fixed ROI40 the LeakyReLU run improved three of four seeds. The small sample and large ReLU variance limit attribution. [Filter code](../src/dip/preprocess.py) · [Regressor experiment](../experiments/sullychen/train_leaky.py)

![Paired validation errors for four seeds. Unsharp masking improves two seeds, and Leaky ReLU improves three.](figures_pub_v4/sullychen/sullychen.png)

*Each line joins the two minimum validation MAEs for one seed, from the open reference marker to the filled marker of the modified run. Δ is the difference between them. Panel a changes sharpening at a fixed 25% crop. Panel b changes the regressor activation at a fixed 40% crop. Both panels use the same scale. Error fell for two seeds with sharpening and three with LeakyReLU, where seed 42 accounts for most of the mean change.* Values: [sharpening](figures_pub_v4/evidence/paired_sharpening.csv), [activation](figures_pub_v4/evidence/paired_activation.csv) · [Plot source](figures_pub_v4/sullychen/sullychen.tex) · [Vector PDF](figures_pub_v4/sullychen/sullychen.pdf)

## Self-recorded simulator experiments

The first simulator logs contained 2,093 Lake and 2,209 Mountain rows. Each track used chronological boundaries at 70% and 85%, with 20 rows excluded immediately before each boundary and a minimum speed of 1 mph. This yielded 2,937 training, 605 validation and 646 test rows. Transfer initialized the Custom model from SullyChen and reset the output layer. All four runs used a LeakyReLU hidden regressor. The three-camera setup also changed sampling, weighting turns by 1.8 and center images by 2. [Self-recorded notebook](../experiments/self-recorded.ipynb)

| Initialization and views | Selected / last epoch | Validation MAE | Turn MAE | Balanced MAE |
|---|---:|---:|---:|---:|
| [Transfer, center](../simulator_experiments/pretrained/history.csv) | 23 / 30 | 0.20472 | 0.38331 | 0.22156 |
| [Scratch, center](../simulator_experiments/from_scratch/history.csv) | 23 / 30 | 0.20951 | 0.40667 | 0.22811 |
| [Transfer, three](../simulator_experiments/pretrained_3cam/history.csv) | 7 / 14 | 0.21564 | 0.35763 | 0.22903 |
| [Scratch, three](../simulator_experiments/from_scratch_3cam/history.csv) | 25 / 30 | 0.21160 | 0.34585 | 0.22426 |

Center-view transfer gave the lower validation error. Scratch training gave the lower three-camera validation error and lower center-only test MAE (0.11382 versus 0.12293). The small sample and different sampling regimes preclude a consistent transfer advantage. The public collection increased coverage of turns and track conditions. [Center-only test results](../simulator_experiments/test_results.csv)

## Public simulator data

![Two strips of 20 recording blocks with blocks 3, 10 and 17 for validation and 5, 12 and 19 for test, an enlarged block boundary with 30 discarded rows on each side, and the camera views taken from each kind of row.](figures_pub_v4/split/split.png)

*Block assignment from the [public training notebook](../experiments/steer-train.ipynb). The strips show block order schematically. The same zero-based indices apply independently to both tracks. Each block loses 30 rows at each end before the 1 mph minimum speed filter. The example camera views come from a separate recording.*

**Historical counts · NOT VERIFIED.** The table preserves the earlier report for comparison. Neither track’s public driving log nor an exported simulator split manifest is versioned. The CSVs in `outputs/` describe SullyChen. The notebook calls `numpy.array_split` on each track separately. [Public dataset](https://www.kaggle.com/datasets/zaynena/selfdriving-car-simulator)

| Track | Original | Train rows | Train turns | Validation rows | Validation turns | Test rows | Test turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lake | 10,615 | 6,591 | 1,092 | 1,412 | 288 | 1,412 | 357 |
| Mountain | 21,828 | 14,121 | 6,975 | 3,030 | 1,539 | 3,094 | 1,459 |
| Total | 32,443 | 20,712 | 8,067 | 4,442 | 1,827 | 4,506 | 1,816 |

Each training row yields a center, left and right image. The respective offsets are 0, +0.20 and −0.20, followed by clipping. Raw sampling weight starts at 1, multiplies by 1.5 for absolute **original** steering ≥0.10 and by 2 for center images. Dividing by the sum within each track gives both tracks equal probability mass. The sampler draws the expanded dataset length with replacement, using seed 42 and batches of 32. The previously reported 62,136 training views and 12,112 zero-steering rows remain **NOT VERIFIED**. Validation and test use each retained center frame once, without augmentation.

Recovery uses OpenCV affine translation on cached 200 × 66 RGB images with replicated borders. Only center views receive this transform. With probability 0.7, draw an integer displacement uniformly from −16 through 16 and add 0.01 times the displacement to the target. Flip independently with probability 0.5, negate the target on a flip, clip to [−1, 1] and normalize the image. The [synchronized example](figures/samples/recording.csv) comes from a separate recording.

![Left, center and right camera views with targets +0.05, −0.15 and −0.35, then the center view shifted 14 pixels left with target −0.29 and reflected with target +0.29.](figures_pub_v4/recovery/recovery.png)

*An illustrative 14-pixel left shift changes −0.15 to −0.29. Reflection gives +0.29. Translation cannot model changes in perspective or occlusion.* [Verified labels](figures_pub_v4/evidence/recovery_labels.csv)

## Public simulator results

The evaluator clips predictions to [−1, 1] before computing absolute errors. For a ground-truth command `y`, straight frames satisfy `abs(y) < 0.10` and turns satisfy `abs(y) >= 0.10`. Balanced MAE is `(straight_mae + turn_mae) / 2`. On validation this gives each group half the weight regardless of its frequency. Each reported metric uses the same row as the minimum Balanced MAE. [Validation comparison](../README.md#experimental-results)

| Configuration | Initialization | Best / logged epochs | History |
|---|---|---:|---|
| Custom RGB | Scratch, LeakyReLU regressor | 15 / 22 | [CSV](../simulator_experiments/public_3cam_scratch/history.csv) |
| Custom Sobel | Scratch, fourth input weights initialized to zero | 19 / 26 | [CSV](../simulator_experiments/public_3cam_sobel/history.csv) |
| Custom Sobel with recovery | Fine-tuning protocol from Custom Sobel, Adam at 0.00003 (original invocation missing) | 7 / 8 | [CSV](../simulator_experiments/sobel_recovery/history.csv) |
| NVIDIA Sobel with recovery | Scratch, ELU | 17 / 24 | [CSV](../simulator_experiments/nvidia_sobel_recovery/history.csv) |

For NVIDIA, the training cell seeds Python, NumPy and PyTorch with 42, scales the initial output weights by 0.01 and zeros the output bias. It uses Adam at 0.0001 and Smooth L1 (β = 0.1) for at most 30 epochs. It saves on strict improvement and stops after seven misses. Turn MAE at epoch 16 was 0.29166, lower than the selected epoch's 0.29761. The straight error fell from 0.13801 to 0.13067 at epoch 17, producing a lower balanced score.

![Training loss falls for all 24 epochs, while balanced validation error reaches its lowest value at epoch 17.](figures_pub_v4/training/training.png)

*The training loss continued to decline after the lowest balanced validation MAE at epoch 17. The saved state dictionary carries no independent epoch identifier.* [History](../simulator_experiments/nvidia_sobel_recovery/history.csv)

![Validation error of four configurations in three panels. Custom + Sobel is lowest overall and balanced, and Custom + Sobel + recovery is lowest on turns.](figures_pub_v4/validation/validation.png)

*The lowest overall and balanced errors occur in the Custom Sobel run. The lowest turn error occurs with Custom Sobel and recovery. Training histories differ and a matched RGB PilotNet baseline is unavailable.*

### Held-out test results

The two archived public test evaluations cover earlier variants. Their ranking differs slightly from validation. Neither recovery model has a saved public test evaluation. [Test scores](../simulator_experiments/public_3cam_sobel/test_results.csv) · [Zero baseline](../simulator_experiments/public_3cam_scratch/test_results.csv)

| Public test MAE | Lake | Mountain | Combined |
|---|---:|---:|---:|
| Constant zero | 0.08881 | 0.26267 | 0.20819 |
| Custom RGB | 0.10566 | 0.23428 | 0.19397 |
| Custom Sobel | 0.10431 | 0.23662 | 0.19516 |

## Road segmentation and deployment

![Two Mountain Track frames, each beside its archived road estimate.](figures_pub_v4/segmentation/segmentation.png)

*Mountain frames 000430 (a, b) and 000780 (c, d), each followed by its archived estimate. These historical overlays are neither ground truth nor runtime inputs. Green marks road candidates, yellow the estimated right boundary and cyan the inferred center.*

The historical approach combined color thresholds, morphology and connected components. In frame 000430 the right edge follows the pavement, though the mask also covers part of the roadside. In frame 000780 an obstacle occupies most of the view and the edge estimate covers only a small region. A width prior cannot recover reliable geometry in every such view. This motivated dropping geometric steering correction. The historical module retains Lane Detection, fusion and Boundary Guard for inspection. The server uses only the clipped CNN prediction for steering. [Historical code](../src/dip/lane_detection.py) · [Deployment](../drive.py)

The [saved examples](figures/samples/) illustrate Lake and Mountain conditions. The frames lack synchronized speed, intervention and lap records. Full-lap completion and success rates remain **NOT VERIFIED**.

![Closed control loop. The simulator sends a camera frame through the CNN to a steering command, and the size of that command sets a target speed that is compared with measured speed to set throttle or brake.](figures_pub_v4/system/system.png)

The [current controller](../drive.py) uses [eight speed knots](../README.md#system-overview). After the car reaches 2 mph, speed below 0.5 mph with throttle at least 0.95 for four seconds sets a warning flag. The flag clears when the condition ends. No automatic reversing or recovery follows.

## Network accounting

![NvidiaSobelCNN. RGB passes unchanged while a fixed Sobel branch adds an edge plane. Five convolutions shrink stacks of 24, 36, 48, 64 and 64 feature maps before a 1,152-value vector feeds layers of 100, 50 and 10 units and one linear steering output.](figures_pub_v4/cnn/cnn.png)

*The [CPU trace](figures_pub_v3/evidence/model_architecture.tsv) records channels, height and width at each convolution. The diagram draws one plane per channel at 0.12 mm per pixel, for photographs and feature maps alike. Parameter counts include biases.* [TikZ](figures_pub_v4/cnn/cnn.tex) · [PDF](figures_pub_v4/cnn/cnn.pdf)

`SteeringCNNWithSobel` inherits the original forward path and prepends edge construction. `NvidiaSobelCNN` replaces the encoder and regressor while inheriting that edge operation. Grayscale weights are (0.299, 0.587, 0.114). Each 3 × 3 Sobel kernel is divided by four. Replicated padding preserves spatial size, and the Euclidean gradient norm is clipped to [0, 1]. The two kernels form a fixed, nonpersistent buffer. [Model source](../src/model.py)

![A camera frame, its lower 75 percent, the resized 66 by 200 RGB input, the absolute horizontal and vertical Sobel responses, and the edge magnitude used as input channel 4.](figures_pub_v4/sobel/sobel.png)

*The derivative panels show absolute values. Panels d to f map 0 to black and 1 to white. A forward hook verified the fourth channel against a separate reconstruction before 8-bit display quantization.* [Method and kernels](figures_pub_v3/evidence/audit.md) · [Float arrays](figures_pub_v3/evidence/planes.npz)

| Operation | Output per image | Trainable parameters, including bias |
|---|---:|---:|
| RGB | 3 × 66 × 200 | 0 |
| Sobel magnitude | 1 × 66 × 200 | 0 |
| Concatenation | 4 × 66 × 200 | 0 |
| Conv1, 5 × 5, stride 2, ELU | 24 × 31 × 98 | 2,424 |
| Conv2, 5 × 5, stride 2, ELU | 36 × 14 × 47 | 21,636 |
| Conv3, 5 × 5, stride 2, ELU | 48 × 5 × 22 | 43,248 |
| Conv4, 3 × 3, stride 1, ELU | 64 × 3 × 20 | 27,712 |
| Conv5, 3 × 3, stride 1, ELU | 64 × 1 × 18 | 36,928 |
| Flatten | 1,152 | 0 |
| Dense + ELU | 100 | 115,300 |
| Dense + ELU | 50 | 5,050 |
| Dense + ELU | 10 | 510 |
| Linear | 1 | 11 |
| **Total** | | **252,819** |

## Reproduction

### Inference and figures

Use the [PowerShell setup](../README.md#installation-and-usage) in the checkout root. The offline smoke test imports the deployed server without starting the listener, verifies the checkpoint hash and observes each learned layer using a real JPEG. CPU inference on frame 011290 returned approximately −0.101942. The reference system used CPython 3.11.0, PyTorch 2.16.0+cpu and the pinned Socket.IO 4.6.1 / Engine.IO 3.13.2 stack. Eventlet 0.41.4 emits a deprecation warning at import. [Requirements](../requirements.txt) · [Smoke test](../scripts/verify_deployment.py)

### Publication figures

The [figure manifest](figures_pub_v4/figure_manifest.md) links each editable TeX master, PDF, SVG and PNG to its source data. The [design review](figures_pub_v4/design_review.md) records the paper references, the CNN concepts and checks at 89 and 160 mm and in grayscale. [View the 160 mm proof](figures_pub_v4/qa/contact_160mm.png).

Use a Bash shell (Git Bash on Windows) with `pdflatex`, poppler and Python 3 with NumPy and OpenCV on PATH. PyTorch is not needed.

```bash
docs/figures_pub_v4/build.sh
```

The [verifier](figures_pub_v4/verify.py) repeats the forward pass from the deployed weights, compares it with the recorded PyTorch trace, extracts recorded metrics and prepares image planes without starting training or the simulator. TikZ and PGFPlots compose the figures. The build exports 400 dpi PNGs and SVGs with outlined text. Edit the TeX files to change labels. See [build details](figures_pub_v4/figure_manifest.md#build).

Earlier versions remain available in the [original figures](figures/), [PlotNeuralNet generator](figures/nvidia_sobel_cnn.py), [original TikZ](figures/nvidia_sobel_cnn.tex), [empirical renderer](../scripts/research_figures.py) and [previous publication set](figures_pub/figure_manifest.md). The [v2 figures](figures_pub_v2/figure_manifest.md) and [v3 figures](figures_pub_v3/figure_manifest.md) remain available for comparison. The [architecture history](figures_pub_v2/cnn_history_audit.md) explains the changes.

### Training records

For the final training procedure, open [steer-train](../experiments/steer-train.ipynb) in a fresh Linux Jupyter workspace with PyTorch and the research libraries. Set `SOURCE` to the checkout and `SIM` to the extracted dataset root. Preserve the nested paths `track1data/track1data/` and `track2data/track2data/`, each containing `driving_log.csv` and `IMG/`. The default cache and output paths require writable `/kaggle/working/`. Run the cells in order through the NVIDIA training call. Use a fresh output directory for each run. The notebook retains the training logic with a standalone setup, cleared outputs and optional comparison calls. The original CUDA package versions were not recorded, so exact numerical replay remains uncertain.

For real-road data, place `data.txt` and `data/` under `DataSet/07012018/`. Both split manifests are included. To regenerate them in a clean checkout, run the commands below in order. [Source dataset](https://github.com/SullyChen/driving-datasets) · [Historical preprocessing plate](figures/preprocessing_pipeline.png) · [Editable source](figures/preprocessing_pipeline.tex)

```powershell
.\.venv-sim\Scripts\python.exe -m scripts.split_data
.\.venv-sim\Scripts\python.exe -m scripts.split_data_by_segment
```

The archived SullyChen GPU scripts expect the checkout at `/kaggle/working/steering-project`. Under `/kaggle/input/datasets/timtimle/`, mount the numbered images at `steering-angle-estimation-sullychen-dataset/DataSet/07012018/data/` and the two segmented train and validation CSVs at `steering-balanced-split/`. The original cache paths and experiment names are preserved. From `experiments/sullychen/` in a fresh CUDA workspace, use the following commands to reproduce the recorded conditions. Each trainer creates its own run directory.

```bash
python build_cache.py
python build_cache_roi0.py
python build_cache_roi40.py
python train_roi0.py roi0
python train_dip_multiseed.py gamma 42
python train_dip_gaussian.py gaussian
python train_leaky.py roi25_leaky 42
for seed in 42 123 2026 3407
do
    python train_dip_multiseed.py control "$seed"
    python train_dip_multiseed.py unsharp "$seed"
    python train_roi40_multiseed.py roi40 "$seed"
    python train_leaky.py roi40_leaky "$seed"
done
```

The separate [MSE trainer](../scripts/train.py) runs the original RGB model for 20 epochs on the segmented manifests. Its output path is `/kaggle/working/steering-balanced-mse/`. Historical training requires the corresponding data and compute environment. The published checkpoint and figures can be checked independently of those runs.
