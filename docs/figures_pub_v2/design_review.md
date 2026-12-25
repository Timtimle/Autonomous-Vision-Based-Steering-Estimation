# Composition goals

1. The reader should understand the variation in scene visibility across recorded simulator images without reading the caption.
2. The reader should understand that speed feeds longitudinal control while the camera drives steering without reading the caption.
3. The reader should understand how signed image derivatives form the extra channel without reading the caption.
4. The reader should understand how view, shift and reflection change the same steering label without reading the caption.
5. The reader should understand where fixed processing ends and how five learned convolutions contract into a scalar regressor without reading the caption.
6. The reader should understand that ordered blocks are assigned before expanding training views without reading the caption.
7. The reader should understand why the saved validation optimum precedes the end of training without reading the caption.
8. The reader should understand which observed configurations minimize different validation errors without reading the caption.
9. The reader should understand whether both changes consistently reduce within-seed error without reading the caption.
10. The reader should understand the variability of historical road overlays and their separation from deployment without reading the caption.

## Review decision

The [160 mm review sheet](qa/contact_160mm.png) shows the complete set. The [89 mm](qa/contact_89mm.png), [182 mm](qa/contact_182mm.png) and [grayscale](qa/contact_grayscale.png) sheets cover the same ten figures. The CNN and training evidence appear together first for review. IDs match the figure manifest.

## Architecture options in evaluation order

1. **PlotNeuralNet with custom TikZ.** Inspected the existing generator, emitted TeX and rendered [dedicated legacy diagram](../figures/nvidia_sobel_cnn.png) from its intact PDF. It already uses custom faces, a parallel branch and a distinct regression head. Its edge formula and count compete with small input labels. Its stacked slices vary in number without a literal channel scale. The external layers import also complicates a standalone edit. This version survived in the checkout, so recovering another copy was unnecessary. The [recovered SVG](legacy_reference/assets/cnn_architecture.svg) is for the earlier pooled baseline and cannot support a deployed-model comparison.
2. **[NN-SVG](https://alexlenail.me/NN-SVG/LeNet.html).** Reviewed the LeNet editor’s depth, height, width, filter and vector-length controls. A sequential stack would still need separate SVG edits for the fixed branch, return paths and activation labels. No NN-SVG output was used.
3. **Direct TikZ selected.** In the [published architecture](cnn/cnn.png), two paths leave one image and meet only at concatenation. The fixed path has its own bracket. No edge equation is repeated from the image-processing figure. The five fronts share a baseline and use width proportional to √W and height proportional to √H. Receding edges scale linearly with C at a fixed angle. This keeps the final single-row map visible while preserving the equality of the last two channel depths. Regression bars shrink with the number of units. Their heights are illustrative and the labels give exact dimensions. The single point denotes one unrestricted output. No internal texture suggests measured feature activations. A verifier checks the TeX parameters against forward hooks. Compared with the [previous flat diagram](../figures_pub/architecture.png), the contraction can be seen before reading any dimensions. Per-layer parameter counts move to the [trace table](evidence/model_architecture.tsv).

## References inspected before drawing

- [Bojarski et al., End to End Learning for Self-Driving Cars](https://arxiv.org/pdf/1604.07316), pp. 3–5, figures 1–4. The acquisition diagram aligns simultaneous cameras. Training separates image and target paths. Inference pares that down to one forward path. The architecture changes geometry at flattening. I borrowed those organizational principles only. The paper’s input representation and printed flatten count do not define this implementation.
- [He et al., CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf), [author version](https://arxiv.org/pdf/1512.03385), figure 3. Aligned stages and consistent routing make differences across networks visible. Here alignment supports comparisons of dimensions, epochs and paired outcomes.
- [IEEE resolution and size](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/) guided the single- and double-column checks. [Nature figure specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) informed contrast and editable vector masters. [ACM COMPASS](https://compass.acm.org/camera-ready-instructions/) and [ACM DIS](https://dis.acm.org/2023/creating-accessible-figures-and-tables/) informed shape redundancy and text descriptions. The review is a design check, without a claim of venue certification.

## Visual QA and revisions

Opened each individual proof and all four final PNG sheets. Each of the ten figures was placed by LaTeX at each requested width and rendered at 150 dpi for on-screen comparison. The grayscale sheet uses the 160 mm assembly. No physical print or timed reader test was conducted. The quick-read judgments below concern the visual hierarchy. The full evidence and captions are in the [manifest](figure_manifest.md).

| ID | What reads first | Review at 89, 160 and 182 mm, including grayscale |
|---|---|---|
| 01 | Open views versus occlusion | Scene names and filename stems separate cleanly. Prefer a smaller placement for the native 320 × 160 frames. |
| 02 | Camera to steering, speed to throttle | Moved the return arrow clear of the image and the target arrow above the graph title. The outer loop is secondary. Prefer 160 mm or wider for the knots near zero. |
| 03 | Crop followed by derivative evidence | The crop rule remains visible against sky and rock. The signed gray scale preserves weak contrast. Use 160 mm to inspect fine edges. |
| 04 | Camera correction versus translation | Corrected a fill that hid both offset labels. Signs and directions agree with the recorded row. The replicated edge remains visible at right. |
| 05 | Parallel input paths, contracting maps, scalar | Removed a redundant panel letter. Labels clear the return lines at all widths. Nominal small type falls to about 5.3 pt at 89 mm. Prefer 160–182 mm. |
| 06 | Interleaved block roles before view expansion | Rebuilt test cells so all three indices print above white. Dark fill and double baseline separate roles in gray. Lengths within the trimmed example are schematic. |
| 07 | Validation minimum before stopping | Moved the minimum label off a grid line and spaced the epoch title away from ticks. Ring and dashed line survive grayscale. Each raw epoch remains visible. |
| 08 | Different rows minimize different metrics | Kept column spans equal, marked minima with diamonds and removed axis arrowheads. Endpoint labels are closest at 89 mm. Prefer 160 mm for numerical reading. |
| 09 | Within-seed direction varies | Fixed late coordinate evaluation in the first proof. Checked all eight segments against the pair table. Open and solid marks distinguish direction without color. |
| 10 | A broad mask versus a narrow patch | Same scale within each pair. The main difference survives grayscale, though individual legacy overlay colors become harder to separate. Retain in color if boundary identities matter. |

All PDFs are single-page and all 53 font descriptors across the ten figure PDFs have embedded font streams. All ten SVGs parse as XML. Image panels are hybrid documents with vector type and original or scientifically processed rasters. A higher PNG export density does not add image detail. For example, a 320 px frame placed at 75 mm has about 108 source pixels per inch. The committed images limit publication sharpness.

## Build and repository checks

Available tools included Git, Python with PyTorch 2.7.1, OpenCV 4.11.0 and NumPy 2.1.2, Node.js 22, Tectonic 0.17, Poppler and MiKTeX executables. MiKTeX failed its startup check and Inkscape was absent from PATH. Tectonic compiled the editable masters. Fontconfig reported an unavailable cache location during compilation. The generated PDFs passed the embedding check. Poppler rendered individual proofs and MuPDF 1.28.6 converted the final PDFs to SVG and PNG. No Python drawing, generated imagery, training or simulator execution was used.

The full [build](build.ps1) exited successfully. Reproduction commands, all export links and input references are in [figure_manifest.md](figure_manifest.md). The ignored qa/.build directory holds local typesetting and conversion dependencies. The [scientific audit](evidence/audit.md) identifies the source revision and verification limits.
