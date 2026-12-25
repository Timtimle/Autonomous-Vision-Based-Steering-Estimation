# Design review, v4

[Manifest and captions](figure_manifest.md) · [160 mm](qa/contact_160mm.png) · [grayscale](qa/contact_160mm_gray.png) · [89 mm](qa/contact_89mm.png) · [CNN comparison](qa/cnn_comparison.png) · [v3 against v4](qa/before_after.png)

## Inventory and decisions

The repository holds four earlier generations: `docs/figures` (original), `docs/figures_pub`, `docs/figures_pub_v2` and `docs/figures_pub_v3`. The README and methodology used v3 before this set. All v3 numbers that were checked agree with the source, so the reasons below are visual unless stated.

| v3 figure (tool) | Problem | Decision |
|---|---|---|
| CNN (TikZ) | A text list beside shrinking rectangles. Channel depth is not drawn, the dense head is a line of words, and the type is slide-sized | REDESIGN |
| System (TikZ, PGFPlots) | Free-floating words, and \|u\| crosses almost the full width | REDESIGN |
| Sobel (TikZ) | Seven panels at three sizes, so crop and resize are not visible | REDESIGN |
| Recovery (TikZ) | Two unrelated column grids; replicated border not marked | REDESIGN |
| Split (TikZ) | Letter tiles read as a calendar, and trimming exists only as text | REDESIGN |
| Training (PGFPlots) | Serif ticks with sans labels, floating "Smooth L1", half of each axis empty | REFINE |
| Validation (PGFPlots) | Plot and table repeat each other. Training differences between runs are not visible | REDESIGN |
| SullyChen (PGFPlots) | Dash pattern breaks the square and diamond markers. Two different y scales make a 0.03 mean change look as large as a 1.0 change | REDESIGN |
| Simulator (TikZ) | Sound. Frames enlarged past their 320 × 160 resolution | REFINE |
| Segmentation (TikZ) | Sound, but historical | SUPPLEMENT |

| Older asset | Decision |
|---|---|
| `docs/figures/nvidia_sobel_cnn.*`, v1 and v2 architecture | KEEP as legacy, compared in the [CNN sheet](qa/cnn_comparison.png) |
| `docs/figures/cnn_architecture.png`, `outputs/cnn_architecture.*` | KEEP. Documents the earlier three-convolution baseline, a different model |
| `docs/figures/dip_examples.*`, `preprocessing_pipeline.*` | KEEP as methodology supplement for the SullyChen experiments |
| Remaining `docs/figures` plots, `figures_pub`, `figures_pub_v2` | DROP FROM MAIN STORY, files preserved |

## Papers studied

The pages below were opened and looked at in their original PDFs. No artwork was copied.

| Paper | Figure, page of the linked PDF | Lesson used here |
|---|---|---|
| Bojarski et al., *End to End Learning for Self-Driving Cars*, [arXiv 1604.07316](https://arxiv.org/pdf/1604.07316), 2016 | Fig. 1 and 2, p. 3 | Cameras are peers in a row. Signal names sit on arrows, and only operations get outlines |
| same | Fig. 3, p. 4 | Inference needs few elements, so details move elsewhere |
| same | Fig. 4, p. 5 | Map planes in two alternating grays, kernels drawn between them, the flatten step as a widening trapezoid. Small sans labels |
| LeCun, Bottou, Bengio, Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proc. IEEE 1998, [authors' copy](https://leon.bottou.org/publications/pdf/ieee-1998.pdf) | Fig. 2, p. 7 | Draw every feature map. Contraction and channel growth then need no explanation. A real input image starts the row |
| Krizhevsky, Sutskever, Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, [NeurIPS 2012](https://papers.nips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) | Fig. 2, p. 5 | Receptive fields link consecutive volumes. Also a warning: overlapping solids hide each other |
| Simonyan, Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015, [arXiv 1409.1556](https://arxiv.org/pdf/1409.1556) | Table 1, p. 3 (the configurations are given as a table) | Repeated operations are stated once per group. The caption says what is omitted |
| Ronneberger, Fischer, Brox, *U-Net*, MICCAI 2015, [arXiv 1505.04597](https://arxiv.org/pdf/1505.04597) | Fig. 1, p. 2 | Bar height is resolution and bar width is channels, with small gray dimensions. Basis of concept C |
| He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016, [arXiv 1512.03385](https://arxiv.org/pdf/1512.03385) | Fig. 2, p. 2 and Fig. 3, p. 4 | The unmodified path is one plain line. Dashes separate a different kind of path |

PaperBanana and all generative image tools were left out entirely.

## CNN concepts

Compared at 160 mm in the [CNN sheet](qa/cnn_comparison.png), next to v3, v2 and the legacy PlotNeuralNet figure.

| | A: one plane per map | B: PlotNeuralNet volumes | C: flat bars |
|---|---|---|---|
| H, W and C drawn | all three, linear | all three, but conv3 to conv5 become slivers | W and C; H is text |
| Specific to this model | yes, shows its four real input channels | partly | partly |
| Fixed branch in grayscale | dashes and real edge images | dashes only | hatching, very clear |
| Resembles a template | no | yes | slightly, U-Net |

**A was selected.** It draws 24, 36, 48, 64 and 64 maps at the scale of the photographs, so a reader sees a 66 × 200 image collapse to 1 × 18. C is the cleanest fallback for a column-width or image-free version.

## Review of each figure

Each render was opened at full size, at 160 mm, at 89 mm and in grayscale.

| Figure | A reader should understand, without the caption | Reference | Main improvement over v3 | Recommendation |
|---|---|---|---|---|
| CNN | that a fixed edge channel joins RGB before five convolutions shrink the image to one steering value | LeCun 2, Bojarski 4 | Geometry now carries the numbers | Replace |
| System | that vision sets steering, and steering plus measured speed set throttle | Bojarski 2 and 3, control block diagrams | Loop is closed through one simulator block. Clip and rate limit have their standard symbols | Replace |
| Sobel | what is cropped, and which edges reach the network | LeCun 2 (real input) | The crop line in (a) meets the top of (b) | Replace |
| Recovery | how a sideways offset changes the steering target | Bojarski 1 and 2 | Same grid in both rows, target shown on a scale | Replace |
| Split | that whole blocks are held out with a gap, and only training rows use three cameras | Bojarski 1 | Trimming is drawn, views are real images | Replace |
| Training | that loss keeps falling after the balanced error stops improving | plain paper plots | Straight error added, so the balanced mean is visible. Direct labels | Replace |
| Validation | that differences are small and no configuration wins every metric | dot plots | Same units in all panels. Each run's training history is stated | Replace |
| SullyChen | whether every seed moved the same way | paired dot plots | One shared scale, and broken markers are gone | Replace |
| Simulator | that the two tracks look very different | U-Net style restraint | Frames near 200 px per inch in one strip | Replace. v3's 2 × 2 grid stays available where larger frames are needed |
| Segmentation | how the archived estimate failed near an obstacle | as above | Smaller, clearly archived | Supplement only |

Corrections made after looking at renders: a macro clash that printed wrong tensor sizes, hairlines that merged conv stacks into solid blocks at low resolution, a math minus sign that read as a dash, connector lines visible through open markers, labels touching lines in the CNN and system figures, and kernels too small to read.

## Unresolved scientific issues

- No RGB-only PilotNet run exists, and the four public configurations differ in more than one factor. There is no controlled Sobel ablation.
- Each public configuration is one run, so no uncertainty can be shown.
- The public driving logs are absent. Row counts cannot be recomputed, and block widths are schematic.
- The call that produced `sobel_recovery` is missing. Its fine-tuning protocol comes from the notebook function.
- The checkpoint does not record its epoch. Epoch 17 follows from the selection rule applied to `history.csv`.
- Laps, interventions and achieved speed are not documented for the simulator frames.
- The revision that produced the archived overlays is unknown. The blue line in (b) is consistent with the left line in `estimate_lane`, but this is not confirmed.
- PyTorch was unavailable for this build. [verify.py](verify.py) reads the checkpoint weights and repeats the forward pass in NumPy. Its output for frame 011290, −0.10194159, matches the PyTorch value recorded in v3, −0.10194157.

## Unresolved visual issues

- At 89 mm the labels shrink to about 4 pt. The photo plates survive, the others need 160 mm or more.
- The archived overlay colors nearly vanish in grayscale. Recoloring them was ruled out, so that plate needs color.
- At true scale, the receptive fields on conv3 and conv4 are very small.
- Source frames are 320 × 160 JPEGs, which limits photographic detail at any export resolution.
