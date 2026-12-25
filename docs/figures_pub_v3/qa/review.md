# Visual review

[Intent and references](reference_study.md) · [Prior set](v2_visual_diagnosis.md) · [Evidence](../figure_manifest.md)

## Architecture decision

Viewed each column of the development comparison at [89 mm](cnn_concepts_89mm.png), [160 mm](cnn_concepts_160mm.png) and [180 mm](cnn_concepts_180mm.png). The three candidates run from top to bottom. Scores are visual judgments, 1 weak through 5 strong, for these drafts before refinement.

| Criterion | A | B | C |
|---|---:|---:|---:|
| Architecture coverage | 4 | 4 | 4 |
| Semantic accuracy | 4 | 4 | 4 |
| Geometry encodes dimensions | 5 | 5 | 4 |
| Branch clarity | 3 | 3 | 5 |
| Tensor legibility | 3 | 3 | 5 |
| Density | 3 | 2 | 4 |
| Hierarchy | 3 | 2 | 5 |
| Print readability | 3 | 2 | 4 |
| Independence from template | 2 | 2 | 5 |
| Fit to this model | 3 | 3 | 5 |

- [A](../cnn/a.tex) uses [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet/tree/e96bc852189c2089dd500527a0a01a5a36e8977e) Box geometry with custom projection, shrinking faces, depth, connections and labels. As in LeNet-5 figure 2, reduction reads at once. Its return path, library label space and compressed last two layers make the input harder to follow even at 180 mm.
- [B](../cnn/b.svg) is the actual editable [NN-SVG](https://github.com/alexlenail/NN-SVG/tree/d72cf1248e15a4c48b3715cd53535153285be306) LeNet export with custom type and branch. Used D3 5 and jsdom 24. The six channel counts, heights and widths follow the [trace](../evidence/model_architecture.tsv) from concatenation through Conv5. Filters 5, 5, 5, 3, 3 are centered, layer gaps 30, 32, 45, 55, 46, 45, 25, 24, 24, 24, plane offset 0.85, square-root dense length scale 20 for 1152, 100, 50, 10, 1. Opacity 1, border width 0.55. Default labels suppressed. At 89 mm the last stacks fuse into dark strokes and receptive fields disappear. Even at full width the branch reads separately from the learned path.
- [C](../cnn/c.tex) combines the upright ordering in Bojarski figure 4 with a direct bypass suggested by He figure 2. Its flat planes preserve the contraction cue of LeNet figure 2 without relying on perspective. The first draft left flattening disconnected and made the processing boundary ambiguous. The [selected revision](../cnn/cnn.tex) puts external operations on a separate line, shows both actual derivatives, makes the join explicit and leads Conv5 directly to a single regression line. Use full width.

Used Tectonic and TeX Gyre Heros for the final figures. Inkscape was unavailable and MiKTeX initialization failed. Neither is required. The comparative renders use resvg and pdftoppm. No generative renderer or Python layout.

## Individual reviews

Reviewed first renders in color and grayscale, revised the masters, then checked the results again. References below correspond to the [study](reference_study.md). Chart design also follows the IEEE and Nature production guidance.

| Subject | Reference | Observation and revision |
|---|---|---|
| Simulator | Bojarski 1 | Centered track names floated in the horizontal gutter. Set them against each frame's left edge and tightened the row spacing. |
| System | Bojarski 3, He 2 | The return crossed the speed heading. Moved the elbow outside the label, extended the simulator input and bracketed the visual model. The measurement line stays below it. |
| Sobel | Bojarski 1, LeCun 1 | A narrow RGB thumbnail made the upper right corner appear empty. Matched the three top heights, added the true crop boundary and kept derivative panels large. |
| Recovery | Bojarski 1–2 | Unlabeled bottom input obscured the switch to a centre crop. Identified it directly and shortened the gap. Kept the correction clear of the image edges. |
| CNN | LeCun 2, Bojarski 4, He 2 | See comparison above. The head now has a continuous route to steering, with stride groups beside five exact shapes. |
| Split | Bojarski 1–2 | Bare multipliers could be read as sampling weights. Named the output views and matched the training swatch to the strips. |
| Training | Bojarski 2 | Scientific notation on one tick and tight epoch labels interfered with scale reading. Used decimal ticks and separated titles from ticks. A ring locates the selected balanced value. |
| Validation | LeCun 1 | Three small plots repeated the v2 interval problem. Switched to one common MAE scale with a numeric comparison and bold minima. |
| SullyChen | Bojarski 2 | Left endpoints collided with the ordinate. Inset both conditions, aligned means and sample SDs, named the seed key and retained distinct strokes and symbols. |
| Archive | Bojarski 1, LeCun 1 | Rotated IDs slowed comparison and overlays lost hue in gray. Turned identifiers horizontally and labeled the estimate column explicitly. Original color is preferable for distinguishing individual line types. |

## Set review

Opened the [89 mm](contact_89mm.png), [160 mm](contact_160mm.png), [180 mm](contact_180mm.png) and [160 mm grayscale](contact_grayscale.png) sheets. These are digital scale proofs. No physical press proof. White gaps between differently proportioned figures belong to the comparison grid. Frame sequences, raw image pairs, feedback paths, spatial contraction, temporal strips and plots have distinct reading orders. Parenthesized letters identify subpanels, while operations carry their own labels. Light rules remain subordinate to the data. The brightest color comes from the preserved archive.

Pass at 160–180 mm. At 89 mm the photographs remain recognizable but the tensor labels, paired endpoints and quantitative ticks need the wider setting. In grayscale, the split letters, marker shapes, line patterns and numeric table remain informative. The two nearest Leaky ReLU observations are close in print. Follow their full trajectories or use the [exact pairs](../evidence/paired.csv).
