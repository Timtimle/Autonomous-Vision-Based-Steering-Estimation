# Autonomous Vision-Based Steering Angle Estimation

[Run the model](#installation-and-usage) · [Training notebook](experiments/steer-train.ipynb) · [Experiment records](docs/methodology.md) · [CNN architecture](#cnn-architecture) · [Figures and evidence](docs/figures_pub_v4/figure_manifest.md) · [Architecture PDF](docs/figures_pub_v4/cnn/cnn.pdf)

## Abstract

A camera model can predict individual steering labels accurately and still struggle to keep a car on the road. Once the prediction moves the vehicle, it also changes the next image the model sees. This project studies that distinction in the Udacity simulator. **Sobel-Enhanced PilotNet with Recovery Augmentation** combines a fixed gradient channel with a five-layer convolutional encoder and trains on displaced and mirrored views. A separate controller adjusts speed as steering demand increases.

At the checkpoint selected by Balanced MAE, the deployed model recorded a center-camera validation MAE of 0.19933. A smaller Sobel model recorded 0.19681. These offline errors describe agreement with recorded labels. Evaluating closed-loop behavior requires separate driving evidence.

## Autonomous Driving Demonstration

![Autonomous driving through a bend on Mountain Track in the Udacity simulator.](docs/figures/mountain_track.gif)

*Mountain Track (Track 2). Six-second excerpt of closed-loop autonomous driving at the original playback speed.*

![Four recorded driving views in one row, two from Lake Track and two from the darker, winding Mountain Track.](docs/figures_pub_v4/simulator/simulator.png)

*Figure 1. Representative closed-loop frames from the NVIDIA recovery configuration on Lake Track (a, b) and Mountain Track (c, d). The views illustrate terrain and lighting. They carry no speed, lap or intervention record.*

The clip and selected frames illustrate closed-loop conditions. Full laps, repeated Mountain completions and sustained driving at 30 mph remain **NOT VERIFIED**.

## System Overview

![Closed control loop. The simulator sends a camera frame through the CNN to a steering command, and the size of that command sets a target speed that is compared with measured speed to set throttle or brake.](docs/figures_pub_v4/system/system.png)

*Figure 2. One telemetry cycle. Only the camera image enters the network. The size of the steering command u sets a target speed, which is capped after lag and limited in how fast it can rise. Measured speed v enters only the throttle calculation. The 30 mph maximum is a controller target.*

The [server](drive.py) decodes each image and clips the predicted steering to [−1, 1]. It interpolates the target speed between these knots.

| Absolute steering | 0 | 0.03 | 0.06 | 0.10 | 0.20 | 0.30 | 0.60 | 1.00 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Target speed (mph) | 30 | 30 | 25 | 20 | 16 | 13 | 10 | 8 |

Inference of at least 100 ms or a telemetry gap of at least 130 ms caps the target at 13 mph for two seconds. After the first target, increases are limited to 5 mph/s with at most 0.25 s credited per update. Throttle is `0.25 × (target − measured speed)`, clipped to [−1, 1]. Negative values command braking. STUCK triggers a warning and log flag only.

## Digital Image Processing

![A camera frame, its lower 75 percent, the resized 66 by 200 RGB input, the absolute horizontal and vertical Sobel responses, and the edge magnitude used as input channel 4.](docs/figures_pub_v4/sobel/sobel.png)

*Figure 3. Mountain Track frame 011290. The dashed line marks the crop, and equal panel widths make the crop and resize visible. Panels d to f show absolute Sobel responses and their clipped magnitude on one scale from 0 to 1. Panel f is the fourth input channel, up to 8-bit rounding for display.*

The input pipeline discards the upper 25% of each image, resizes the remaining region to 200 × 66 pixels with area interpolation, converts BGR to RGB and scales intensities to [0, 1]. Inside the model, a weighted grayscale image supplies two fixed Sobel filters. The network concatenates their clipped gradient magnitude with RGB. In the example above, the gradient channel highlights both pavement boundaries and vegetation. It contains no explicit road classification. [Preprocessing](src/dip/preprocess.py) · [Sobel implementation](src/model.py)

## Recovery Augmentation

The training data include side cameras to show the road from displaced viewpoints. A left view receives a +0.20 steering correction and a right view receives −0.20. For center views, recovery augmentation shifts the image horizontally with probability 0.7. The shift is an integer from −16 to +16 pixels. Each pixel adds 0.01 to the steering label. An independent horizontal flip reverses the steering sign with probability 0.5 for any camera. The final target is clipped to [−1, 1].

![Left, center and right camera views with targets +0.05, −0.15 and −0.35, then the center view shifted 14 pixels left with target −0.29 and reflected with target +0.29.](docs/figures_pub_v4/recovery/recovery.png)

*Figure 4. One recorded Lake Track triplet illustrates the training rule. The scale under each view marks its steering target between −0.4 and +0.4. The bottom row follows a single center view through a 14-pixel left shift and a flip, and brackets mark the replicated border. Translation approximates recovery without reproducing perspective or occlusion changes.*

The translation replicates border pixels. [Recorded label](docs/figures/samples/recording.csv) · [RecoveryDataset](experiments/steer-train.ipynb)

## CNN Architecture

![NvidiaSobelCNN. RGB passes unchanged while a fixed Sobel branch adds an edge plane. Five convolutions shrink stacks of 24, 36, 48, 64 and 64 feature maps before a 1,152-value vector feeds layers of 100, 50 and 10 units and one linear steering output.](docs/figures_pub_v4/cnn/cnn.png)

*Figure 5. NvidiaSobelCNN combines the three RGB planes with a fixed edge magnitude plane. Every rectangle in the encoder is one feature map, drawn at the same pixel scale as the photographs. Labels show channels × height × width. Dashed arrows mark the fixed branch, which has no trainable weights. Lengths in the regression head are proportional to the number of units. No learned activations are shown.*

The first three convolutions use 5 × 5 kernels with stride 2. Two 3 × 3 convolutions with stride 1 reduce the output to 64 × 1 × 18. The encoder uses neither spatial padding nor pooling. The 1,152 flattened features pass through hidden layers of 100, 50 and 10 units. Each convolution and hidden layer uses ELU. A linear output predicts steering, which the server clips to [−1, 1].

Forward hooks on the deployed checkpoint verified the tensor shapes. The network has **252,819 trainable parameters**, including biases.

[Model](src/model.py) · [Layer counts](docs/methodology.md#network-accounting) · [Forward trace](docs/figures_pub_v3/evidence/model_architecture.tsv) · [Editable TikZ](docs/figures_pub_v4/cnn/cnn.tex) · [Vector PDF](docs/figures_pub_v4/cnn/cnn.pdf)

## Dataset and Training Methodology

![Two strips of 20 recording blocks with blocks 3, 10 and 17 for validation and 5, 12 and 19 for test, an enlarged block boundary with 30 discarded rows on each side, and the camera views taken from each kind of row.](docs/figures_pub_v4/split/split.png)

*Figure 6. The [training notebook](experiments/steer-train.ipynb) assigns consecutive recording blocks within each track before filtering or adding camera views. Block widths are schematic. Thirty rows are discarded at each end of every block. Each retained row supplies three training views or one evaluation view.*

The public track logs and a simulator split manifest are absent from Git. Historical row and image totals remain **NOT VERIFIED** in this checkout. See [partition details](docs/methodology.md#public-simulator-data) and the [source dataset](https://www.kaggle.com/datasets/zaynena/selfdriving-car-simulator).

The sampler draws with replacement, increases the weight of turns and center views and gives each track equal total weight. The final protocol uses Adam at 0.0001, batches of 32 and Smooth L1 loss with β = 0.1.

## Experimental Results

All entries below use the validation epoch with the lowest Balanced MAE for that run. A turn has an absolute target of at least 0.10. Balanced MAE averages straight and turn MAE with equal weight. Overall MAE weights every frame equally.

| Model and history | Epoch | MAE ↓ | Turn MAE ↓ | Balanced MAE ↓ |
|---|---:|---:|---:|---:|
| [Custom RGB CNN](simulator_experiments/public_3cam_scratch/history.csv) | 15 | 0.20395 | 0.30788 | 0.21961 |
| [Custom CNN + Sobel](simulator_experiments/public_3cam_sobel/history.csv) | 19 | **0.19681** | 0.30508 | **0.21312** |
| [Custom CNN + Sobel + recovery](simulator_experiments/sobel_recovery/history.csv) | 7 | 0.20095 | **0.29506** | 0.21513 |
| [NVIDIA CNN + Sobel + recovery](simulator_experiments/nvidia_sobel_recovery/history.csv) | 17 | 0.19933 | 0.29761 | 0.21414 |

![Training loss falls for all 24 epochs, while balanced validation error reaches its lowest value at epoch 17.](docs/figures_pub_v4/training/training.png)

*Figure 7. NVIDIA training history, unsmoothed. The dashed lines mark epoch 17, when balanced validation MAE, the mean of the straight and turn errors, reached its minimum of 0.21414. Seven further epochs without a lower Balanced MAE triggered early stopping at epoch 24. The vertical axes do not start at zero.*

The Custom recovery protocol fine-tunes a Sobel checkpoint. The original invocation is absent. The NVIDIA run started from scratch. The table ranks specific runs with different histories. The available test CSVs cover the two earlier public models. [Test results and interpretation](docs/methodology.md#public-simulator-results)

![Validation error of four configurations in three panels. Custom + Sobel is lowest overall and balanced, and Custom + Sobel + recovery is lowest on turns.](docs/figures_pub_v4/validation/validation.png)

*Figure 8. Validation errors at each run’s minimum Balanced MAE. Filled markers show the lowest error in each panel. The panels cover different ranges at the same scale. Each configuration is a single run with its own training history, so the comparison does not isolate the effect of Sobel or recovery.* [Plot source](docs/figures_pub_v4/validation/validation.tex) · [Selected rows](docs/figures_pub_v4/evidence/validation.csv) · [Vector PDF](docs/figures_pub_v4/validation/validation.pdf)

## Development and Alternative Approaches

The project began with a three-convolution Custom CNN on SullyChen road images. The [paired road-image experiments](docs/methodology.md#segmented-split-and-preprocessing) compare sharpening and activation changes across four seeds. Moving to the simulator introduced a different camera perspective and steering scale. On self-recorded data, transfer learning and training from scratch traded places as the camera setup changed. The larger public collection supported three-camera experiments across both tracks.

[Historical road segmentation](docs/methodology.md#road-segmentation-and-deployment) sometimes lost the visible road near obstacles, making geometric corrections unreliable. Lane Detection and Boundary Guard are absent from the final steering controller. Subsequent work added Sobel features, recovery examples, the PilotNet encoder and steering-dependent braking. [Historical figures, results and development notes](docs/methodology.md)

## Installation and Usage

Use 64-bit Python 3.11 on Windows. From the repository root in PowerShell, create the environment once or use an existing compatible one. The CPU checkpoint is included.

```powershell
py -3.11 -m venv .venv-sim
.\.venv-sim\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-sim\Scripts\python.exe -m scripts.verify_deployment
.\.venv-sim\Scripts\python.exe drive.py
```

Download and extract the **Term 1, Version 2** Windows build. With the server listening on `127.0.0.1:4567`, open the simulator, select a track and choose **Autonomous Mode**. The console reports steering, speed, target and throttle every 150 telemetry frames. Use Ctrl+C to stop the server. [Udacity simulator builds](https://github.com/udacity/self-driving-car-sim#term-1) · [Reproduction instructions](docs/methodology.md#reproduction)

## Repository Structure

| Location | Contents |
|---|---|
| [src](src/) and [drive.py](drive.py) | Model hierarchy, image processing, historical segmentation and simulator server |
| [experiments](experiments/) and [scripts](scripts/) | Training notebooks, evaluation, split generation, checks and plots |
| [simulator_experiments](simulator_experiments/) | Simulator histories, selected test scores and [deployment weights](simulator_experiments/nvidia_sobel_recovery/best_model.pth) |
| [steering-dip](steering-dip/) and [outputs](outputs/) | SullyChen histories, split manifests and baseline figures |
| [docs](docs/) | Experimental protocol, [publication figures](docs/figures_pub_v4/figure_manifest.md), [print proofs](docs/figures_pub_v4/qa/contact_160mm.png) and selected frames |

## Limitations and Future Work

Several comparisons use a single seed. No matched RGB-only PilotNet run isolates the Sobel contribution. Repeated laps may place visually similar scenes in separate temporal blocks. Generalization to unseen roads remains untested. A stronger evaluation would pair seeds and training budgets, then measure interventions, completed laps and speed profiles across repeated runs on each track.

## References

- Bojarski et al. (2016). [End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316)
- Bojarski et al. (2017). [Explaining How a Deep Neural Network Trained with End-to-End Learning Steers a Car](https://arxiv.org/abs/1704.07911)
- Udacity. [Behavioral Cloning Project](https://github.com/udacity/CarND-Behavioral-Cloning-P3) · [Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim)
- SullyChen. [Driving Datasets](https://github.com/SullyChen/driving-datasets)
- Zhenye Na. [Self-Driving Car Simulator dataset](https://www.kaggle.com/datasets/zaynena/selfdriving-car-simulator)
- Haris Iqbal. [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet)
