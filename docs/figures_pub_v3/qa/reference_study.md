# Reading the original figures

Inspected the following paper pages visually before composing v3. Page numbers refer to the linked versions. Weights count perceived levels of emphasis, a design judgment. The source papers supply design precedents only.

| Source | Figure and page | Geometry and hierarchy | Space, type, weights | Transfer and omissions |
|---|---|---|---|---|
| [Bojarski et al., End to End Learning for Self-Driving Cars, arXiv 2016](https://arxiv.org/pdf/1604.07316#page=3) | 1, p. 3 | Three coequal cameras converge with a separate label stream | Generous fan-in, few nouns, three weights | Align synchronized views. Omit device pictures and hardware detail. |
| Same paper | 2, p. 3 | Label correction above image transformation, error returns below | Clear center, perimeter routing, medium type density, three weights | Attach augmentation to the label it changes. Leave optimizer details to prose. Avoid saturated operation boxes. |
| Same paper | 3, p. 4 | One horizontal inference path | Sparse connectors, three names, two weights | Prioritize camera steering over diagnostics. Their hardware interface and single path omit our speed feedback. |
| Same paper | 4, p. 5 | Map stacks collapse into vector bars, operations beside layers | Narrow upright column, dense annotation at right, three weights | Indicate flattening by a change in geometry. Individual weights omitted. Do not borrow its dimensions or YUV input. |
| [LeCun, Bottou, Bengio and Haffner, Gradient-Based Learning Applied to Document Recognition, Proc. IEEE 1998](https://cs.nyu.edu/~yann/2010f-G22-2565-001/diglib/lecun-98.pdf#page=2) | 1, p. 2 | Extraction and classification separated by the vector between them | Centered vertical gaps, sparse labels, two weights | Name the signal at the boundary. Omit module internals at system scale. Avoid identical boxes for different tensors. |
| Same paper | 2, p. 7 | Contracting planes, growing map stacks and selected local connections | Layer labels above, operations below, moderate density, three weights | Use shape to tell resolution from depth. Omit full connectivity. No subsampling or Gaussian output belongs in this project. |
| [He et al., Deep Residual Learning for Image Recognition, CVPR 2016, author PDF](https://arxiv.org/pdf/1512.03385#page=2) | 2, p. 2 | A plain side path rejoins a weighted route at a single operator | Air inside bypass, minimal math, two weights | Keep the bypass uninterrupted. The paper omits tensor scales. Use concatenation here, never its addition sign. |
| [Ronneberger et al., U-Net, MICCAI 2015](https://arxiv.org/pdf/1505.04597#page=2) | 1, p. 2 | Varying height and width encode resolution and depth, alignments identify paired scales | Open center, tightly grouped stages, small dimensions, three weights | Separate scale from topological routing. Omit per-layer accounting. Avoid copying the decoder, copy links or multicolor legend. |

[IEEE production guidance](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/) and [dimensions](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/) inform single and double column proofs. [Nature figure specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) inform readable final-size text, vector editing, redundant encodings and minimal non-data ink. The available JPEGs limit optical detail even in a high-resolution export. No third-party figure is distributed.

## Design intents set before rendering

**1 · simulator** — The reader should understand how visibility differs across the two simulator tracks within 3–5 seconds without reading the caption.

**2 · system** — The reader should understand how the camera controls steering while speed controls throttle within 3–5 seconds without reading the caption.

**3 · sobel** — The reader should understand which image information is retained in the fourth channel within 3–5 seconds without reading the caption.

**4 · recovery** — The reader should understand how real camera offsets and synthetic transformations change the same label within 3–5 seconds without reading the caption.

**5 · cnn** — The reader should understand how preserved colour joins a fixed edge plane before spatial contraction and steering regression within 3–5 seconds without reading the caption.

**6 · split** — The reader should understand why a retained recording row yields three training views or one evaluation view within 3–5 seconds without reading the caption.

**7 · training** — The reader should understand why the selected epoch precedes the end of training within 3–5 seconds without reading the caption.

**8 · validation** — The reader should understand whether the same configuration minimizes all three validation errors within 3–5 seconds without reading the caption.

**9 · sullychen** — The reader should understand whether the direction of the paired change is consistent across seeds within 3–5 seconds without reading the caption.

**10 · segmentation** — The reader should understand how much of each historical frame received a road estimate within 3–5 seconds without reading the caption.
