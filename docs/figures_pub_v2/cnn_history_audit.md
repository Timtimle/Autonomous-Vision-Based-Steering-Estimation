# What changed in the architecture section?

At the start of the redesign, GitHub main pointed to 4e34ca4. The original local main and the remote tip share parent e0b85cb and **the same tree** 247372661fb40f2a8b9e70fc907485f2f006d205. Their hashes differ. The audit records that revision before publication of v2. No branch was reset.

## Evidence trail

- d6c8aab linked assets/cnn_architecture.svg for the earlier SteeringCNN. 2c4199a **deleted** that path. [Recovered original](legacy_reference/assets/cnn_architecture.svg) from d6c8aab via git archive, blob a4e3bc651790a63bede4be4dc71ec01b2755b85c verified with git hash-object. This is a different network.
- 6e77758 added outputs/cnn_architecture.tex and PDF. c68bada embedded docs/figures/cnn_architecture.png for the pooled baseline. Its generator is scripts/visualize_model_paper.py. Those files remain.
- 441ab69 added the NvidiaSobelCNN implementation and replaced the baseline image link with docs/figures/nvidia_sobel_cnn.png. It added the dedicated PlotNeuralNet generator (.py), emitted TikZ (.tex), PDF and PNG. 6cc8a7b revised all four. The Python source imports pycore.tikzeng, traces layers and emits custom TikZ. The TeX imports PlotNeuralNet layers. The archive has no corresponding Nvidia SVG at this stem.
- [4e34ca4](https://github.com/Timtimle/Autonomous-Vision-Based-Steering-Estimation/commit/4e34ca49feb9f83fe189a82e98b2635ec49b5b91) changed the README embed from docs/figures/nvidia_sobel_cnn.png to docs/figures_pub/architecture.png and changed both PDF and generator links. It added the flat PDF, SVG and PNG, plus scripts/build_publication_figures.py with architecture(). It neither moved nor deleted the dedicated set. Local sibling 6b5bf80 made the same tree change. The parent-to-tip diff for src, drive.py and simulator_experiments is empty.
- **Reason documented** in [the previous manifest](../figures_pub/figure_manifest.md), item 5, is to display computation order and per-layer counts. The commit subject is “Redesign research figures”. Any deeper motive, accidental omission or claim that the old tool failed is **NOT VERIFIED**. This is a display substitution. No CNN implementation change accompanied it.

[Legacy proof](../figures/nvidia_sobel_cnn.png) · [Flat proof](../figures_pub/architecture.png) · [Published architecture](cnn/cnn.pdf). All legacy sources that remain in the tree are used in place.

## Commands and starting records

The first checkout returned no lines for git status --short, 6b5bf80c9f739b8e76437c11a118af83e6e7f3c8 for git rev-parse HEAD and main for git branch --show-current. Its git log --oneline --decorate --all -n 30 had the same list below, with 4e34ca4 (origin/main, origin/HEAD) and 6b5bf80 (HEAD -> main, figures-publication-redesign). Repository is not shallow.

Worktree before new files

~~~
git status --short
git rev-parse HEAD
4e34ca49feb9f83fe189a82e98b2635ec49b5b91
git branch --show-current
figures-publication-redesign-v2
git log --oneline --decorate --all -n 30
4e34ca4 (HEAD -> figures-publication-redesign-v2, origin/main, origin/HEAD) Redesign research figures
6b5bf80 (main, figures-publication-redesign) Redesign research figures
e0b85cb Improve cornering speed control
efb9c45 Embed Mountain Track demo in README
6cb86bf Add Mountain Track demo GIF
c4863d5 Remove author line from README
6cc8a7b Update architecture diagrams and result plots
441ab69 Add NVIDIA Sobel CNN and simulator experiments
769f371 Clean up README header
1c84863 Add road preprocessing diagram
c68bada Add research figures and validation details
828b49e Expand README with experiment results
6e77758 Implement preprocessing and steering CNN
2c4199a Replace SVG diagrams with LaTeX sources
d6c8aab Document methodology and model architecture
a70a3a7 Initialize dataset analysis
~~~

Additional history checks from repository root

~~~
git log --all --name-status -- docs/figures docs/figures_pub README.md
git log --all --oneline --name-status -- '*architec*' '*cnn*' src/model.py
git log --all --follow -- docs/figures/nvidia_sobel_cnn.py
git log --all --follow -- docs/figures/nvidia_sobel_cnn.tex
git log --all --follow -- docs/figures_pub/architecture.png
git show 441ab69:docs/figures/nvidia_sobel_cnn.py
git show 4e34ca4:docs/figures/nvidia_sobel_cnn.tex
git log -p -- README.md
git diff e0b85cb..4e34ca4 -- README.md docs/figures docs/figures_pub
git diff --name-only e0b85cb 4e34ca4 -- src drive.py simulator_experiments
~~~
