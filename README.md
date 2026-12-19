# Autonomous Vision-Based Steering Angle Estimation

[Run the model](#installation-and-usage) · [Training notebook](experiments/steer-train.ipynb) · [Experiment records](docs/methodology.md) · [Architecture PDF](docs/figures/nvidia_sobel_cnn.pdf)

## Abstract

A camera model can predict individual steering labels accurately and still struggle to keep a car on the road. Once the prediction moves the vehicle, it also changes the next image the model sees. This project studies that distinction in the Udacity simulator. **Sobel-Enhanced PilotNet with Recovery Augmentation** combines a fixed gradient channel with a five-layer convolutional encoder and trains on displaced and mirrored views. A separate controller adjusts speed as steering demand increases.

The deployed model achieved a validation mean absolute error (MAE) of 0.19933 on 4,442 center-camera images. A smaller Sobel model achieved 0.19681. The author chose the PilotNet adaptation after observing its behavior in the simulator, including a completed Mountain Track run. This difference in model preference motivates evaluating steering predictions both offline and in closed loop.

## Autonomous Driving Demonstration

![Autonomous driving through a bend on Mountain Track in the Udacity simulator.](docs/figures/mountain_track.gif)

*Mountain Track (Track 2). Six-second excerpt of closed-loop autonomous driving at the original playback speed.*

![Lake Track approach and shoreline followed by a Mountain Track descent and a bend in shadow.](docs/figures/simulator.png)

*Figure 1. Camera frames saved during simulator runs with the NVIDIA recovery configuration. The four views illustrate terrain and lighting across the two tracks.*

The author reports completing Track 2 and describes subsequent tests with higher target speeds and stronger braking as successful. The short demonstration and saved frames illustrate closed-loop behavior; they do not establish full-lap completion. Full-lap recordings, repeated completions and a sustained 30 mph lap remain unverified.

## System Overview

![Camera and speed feedback through image processing, the neural network and proportional throttle control.](docs/figures/system.png)

*Figure 2. One telemetry cycle. Only the camera image enters the network. Measured speed enters the throttle calculation.*

The server decodes the simulator's JPEG, predicts one steering value and clips it to [−1, 1]. It linearly interpolates the target speed between the following points. The controller multiplies the difference between target and measured speed by 0.25 and clips the resulting throttle to [−1, 1]. Negative output commands braking. The upper target of 30 mph applies at zero steering. [Controller implementation](drive.py)

| Absolute steering | 0 | 0.05 | 0.10 | 0.30 | 0.60 | 1.00 |
|---|---:|---:|---:|---:|---:|---:|
| Target speed (mph) | 30 | 28 | 22 | 15 | 10 | 8 |

## Digital Image Processing

![A simulator image, retained road region, resized RGB, horizontal and vertical gradients, and the Sobel magnitude.](docs/figures/features.png)

*Figure 3. Mountain Track frame 011290. The dashed line marks the first retained row. The two gradient components and their magnitude share the intensity range [0, 1]. A forward pre-hook verifies the displayed edge plane against the actual tensor entering Conv1.*

The input pipeline discards the upper 25% of each image, resizes the remaining region to 200 × 66 pixels with area interpolation, converts BGR to RGB and scales intensities to [0, 1]. Inside the model, a weighted grayscale image supplies two fixed Sobel filters. The network concatenates their clipped gradient magnitude with RGB. In the example above, the gradient channel highlights both pavement boundaries and vegetation. It contains no explicit road classification. [Preprocessing](src/dip/preprocess.py) · [Sobel implementation](src/model.py)

## Proposed Method

The training data include side cameras to show the road from displaced viewpoints. A left view receives a +0.20 steering correction and a right view receives −0.20. For center views, recovery augmentation shifts the image horizontally with probability 0.7. The shift is an integer from −16 to +16 pixels. Each pixel adds 0.01 to the steering label. An independent horizontal flip reverses the steering sign with probability 0.5 for any camera. The final target is clipped to [−1, 1].

![Synchronized camera views and the change from −0.15 to −0.29 after translation, then to +0.29 after reflection.](docs/figures/recovery.png)

*Figure 4. One recorded Lake Track triplet illustrates the training rule. The bottom row follows a single center view through a 14-pixel left shift and a flip.*

Translation approximates a recovery situation. It replicates border pixels and cannot reproduce the changes in perspective and occlusion caused by moving a physical camera. [Recorded label](docs/figures/samples/recording.csv) · [RecoveryDataset](experiments/steer-train.ipynb)

## CNN Architecture

NvidiaSobelCNN extends the NVIDIA PilotNet design by concatenating a fixed Sobel edge channel with the RGB input before feature extraction.

![PlotNeuralNet view of the RGB and Sobel paths, five ELU convolution stages, flattening and the steering head.](docs/figures/nvidia_sobel_cnn.png)

*Figure 5. (a) Fixed Sobel gradients add a fourth input channel. (b) Five convolutional layers extract features. (c) Three hidden dense layers precede the linear steering output. The forward pass verifies all tensor dimensions and the 252,819 trainable parameters. Dimensions use channel × height × width order; the block geometry is schematic.*

Three stride-two convolutions reduce spatial resolution, followed by two stride-one convolutions. The final 64 × 1 × 18 tensor flattens to 1,152 features. Hidden dense layers have 100, 50 and 10 units. All five convolutions and three hidden dense layers use ELU. The last linear layer produces an unconstrained scalar on the normalized steering scale. The model uses no pooling or output activation. [Layer counts](docs/methodology.md#network-accounting) · [PlotNeuralNet generator](docs/figures/nvidia_sobel_cnn.py) · [TikZ](docs/figures/nvidia_sobel_cnn.tex) · [Vector PDF](docs/figures/nvidia_sobel_cnn.pdf)

## Dataset and Training Methodology

The public simulator logs contain 10,615 Lake rows and 21,828 Mountain rows, each with three synchronized images. The split assigns contiguous blocks within each track, trims block boundaries and filters low-speed rows before expanding training views. This keeps simultaneous camera observations in the same partition. [Public dataset](https://www.kaggle.com/datasets/zaynena/selfdriving-car-simulator) · [Partition details](docs/methodology.md#public-simulator-data)

| Partition | Recording rows | Camera images | Views |
|---|---:|---:|---|
| Original | 32,443 | 97,329 | All three |
| Training | 20,712 | 62,136 | All three |
| Validation | 4,442 | 4,442 | Center |
| Test | 4,506 | 4,506 | Center |

Of the retained training rows, 12,112 have zero steering. The sampler increases the weight of turns and center views and gives each track equal total weight. Each epoch draws 62,136 examples **with replacement**, so individual images can repeat or be skipped. Training used Adam at 0.0001, batches of 32 and Smooth L1 loss with β = 0.1.

## Experimental Results

All entries below use the validation epoch with the lowest Balanced MAE for that run. A turn has an absolute target of at least 0.10. Balanced MAE averages straight and turn MAE with equal weight. Overall MAE weights every frame equally.

| Model and history | Epoch | MAE ↓ | Turn MAE ↓ | Balanced MAE ↓ |
|---|---:|---:|---:|---:|
| [Custom RGB CNN](simulator_experiments/public_3cam_scratch/history.csv) | 15 | 0.20395 | 0.30788 | 0.21961 |
| [Custom CNN + Sobel](simulator_experiments/public_3cam_sobel/history.csv) | 19 | **0.19681** | 0.30508 | **0.21312** |
| [Custom CNN + Sobel + recovery](simulator_experiments/sobel_recovery/history.csv) | 7 | 0.20095 | **0.29506** | 0.21513 |
| [NVIDIA CNN + Sobel + recovery](simulator_experiments/nvidia_sobel_recovery/history.csv) | 17 | 0.19933 | 0.29761 | 0.21414 |

![Training loss continues downward while validation errors fluctuate after the selected epoch.](docs/figures/training.png)

*Figure 6. NVIDIA training history. The dashed line marks epoch 17. Seven further epochs without a lower Balanced MAE triggered early stopping at epoch 24.*

The Custom recovery run fine-tuned a Sobel checkpoint. The NVIDIA run started from scratch. The table ranks specific runs with different histories. The available test CSVs cover the two earlier public models. [Test results and interpretation](docs/methodology.md#public-simulator-results)

![Overall and turn validation MAE for the four simulator training configurations.](docs/figures/validation_comparison.png)

*Figure 7. Validation errors at each run's minimum Balanced MAE. Both axes start at zero and use the same scale. These are separate training configurations, with no repeated-run uncertainty estimates.* [Plot source](scripts/plot_results.py) · [Vector PDF](docs/figures/validation_comparison.pdf)

## Development and Alternative Approaches

The project began with a three-convolution Custom CNN on SullyChen road images. Experiments varied the crop, filtering and activation function. Moving to the simulator introduced a different camera perspective and steering scale. On self-recorded data, transfer learning and training from scratch traded places as the camera setup changed. The larger public collection supported three-camera experiments across both tracks.

Road segmentation sometimes lost the visible road near obstacles, making geometric corrections unreliable. Lane Detection and Boundary Guard are absent from the final steering controller. Subsequent work added Sobel features, recovery examples, the PilotNet encoder and steering-dependent braking. [Historical figures, results and development notes](docs/methodology.md)

## Installation and Usage

Use 64-bit Python 3.11 on Windows. From the repository root in PowerShell, create the environment once or use an existing compatible one. The CPU checkpoint is included.

```powershell
py -3.11 -m venv .venv-sim
.\.venv-sim\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-sim\Scripts\python.exe -m scripts.verify_deployment
.\.venv-sim\Scripts\python.exe drive.py
```

Download and extract the **Term 1, Version 2** Windows build. With the server listening on `127.0.0.1:4567`, open the simulator, select a track and choose **Autonomous Mode**. The console reports steering, speed, target and throttle every ten telemetry frames. Use Ctrl+C to stop the server. [Udacity simulator builds](https://github.com/udacity/self-driving-car-sim#term-1) · [Reproduction instructions](docs/methodology.md#reproduction)

## Repository Structure

| Location | Contents |
|---|---|
| [src](src/) and [drive.py](drive.py) | Model hierarchy, image processing, historical segmentation and simulator server |
| [experiments](experiments/) and [scripts](scripts/) | Training notebooks, evaluation, split generation, checks and plots |
| [simulator_experiments](simulator_experiments/) | Simulator histories, selected test scores and [deployment weights](simulator_experiments/nvidia_sobel_recovery/best_model.pth) |
| [steering-dip](steering-dip/) and [outputs](outputs/) | SullyChen histories, split manifests and baseline figures |
| [docs](docs/) | Experimental protocol, figure sources and selected frames |

## Limitations and Future Work

Several comparisons use a single seed. No matched RGB-only PilotNet run isolates the Sobel contribution. Repeated laps may place visually similar scenes in separate temporal blocks. Generalization to unseen roads remains untested. A stronger evaluation would pair seeds and training budgets, then measure interventions, completed laps and speed profiles across repeated runs on each track.

## References

- Bojarski et al. (2016). [End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316)
- Bojarski et al. (2017). [Explaining How a Deep Neural Network Trained with End-to-End Learning Steers a Car](https://arxiv.org/abs/1704.07911)
- Udacity. [Behavioral Cloning Project](https://github.com/udacity/CarND-Behavioral-Cloning-P3) · [Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim)
- SullyChen. [Driving Datasets](https://github.com/SullyChen/driving-datasets)
- Zhenye Na. [Self-Driving Car Simulator dataset](https://www.kaggle.com/datasets/zaynena/selfdriving-car-simulator)
- Haris Iqbal. [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet)
