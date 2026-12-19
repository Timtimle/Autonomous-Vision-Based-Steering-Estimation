"""Render NvidiaSobelCNN with PlotNeuralNet. Add --system to build system.png too."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from torch import nn

FIGURES = Path(__file__).resolve().parent
ROOT = FIGURES.parents[1]
sys.path.insert(0, str(ROOT))
from src.model import NvidiaSobelCNN

PLOT = ROOT.parent / "PlotNeuralNet"
if not (PLOT / "pycore/tikzeng.py").is_file():
    raise FileNotFoundError("Clone PlotNeuralNet beside this project.")
sys.path.insert(0, str(PLOT))
from pycore.tikzeng import to_head, to_begin, to_Conv, to_end


def trace():
    model = NvidiaSobelCNN().eval()
    layers = [*model.features, *model.regressor]
    assert [type(m) for m in layers] == (
        [nn.Conv2d, nn.ELU] * 5 + [nn.Flatten] + [nn.Linear, nn.ELU] * 3 + [nn.Linear]
    )
    stages = []
    handles = []

    def record(layer, inputs, output):
        shape = tuple(output.shape[1:])
        count = sum(p.numel() for p in layer.parameters() if p.requires_grad)
        if not stages:
            assert tuple(inputs[0].shape) == (1, 4, 66, 200)
        stages.append((layer, shape, count))
        print(type(layer).__name__, shape, count)

    for layer in layers:
        if isinstance(layer, (nn.Conv2d, nn.Flatten, nn.Linear)):
            handles.append(layer.register_forward_hook(record))
    with torch.inference_mode():
        model(torch.zeros(1, 3, 66, 200))
    for handle in handles:
        handle.remove()
    assert sum(n for _, _, n in stages) == 252_819
    return stages


def feature_map(name, x, y, height, depth, width, planes, fill):
    """Use PlotNeuralNet's Box projection, with slices along the channel axis."""
    # Box scales all three dimensions by 0.2 cm. The origin is its west face.
    origin = f"({x - width / 2:.4f},{y},0)"
    box = to_Conv(name, "", "", to=origin, width=round(5 * width, 4),
                  height=round(5 * height, 4), depth=round(5 * depth, 4))
    parts = [rf"\def\ConvColor{{{fill}}}", box, rf"\faces{{{name}}}{{{fill}}}"]
    if name == "stack":
        parts.append(r"\sobelplane{stack}")
    for i in range(1, planes):
        t = i / planes
        pts = []
        for face in ("nearsouth", "nearnorth", "farnorth"):
            pts.append(rf"($({name}-{face}west)!{t:.4f}!({name}-{face}east)$)")
        parts.append(r"\draw[slice] " + " -- ".join(pts) + ";")
    return "\n".join(parts)


def diagram(stages):
    total = sum(count for _, _, count in stages)
    parts = [to_head("../PlotNeuralNet").replace("border=8pt", "border=3pt"),
             r"""
\usetikzlibrary{calc}
\definecolor{ink}{gray}{0.12}
\definecolor{maptone}{RGB}{103,153,193}
\definecolor{inputtone}{RGB}{80,166,146}
\definecolor{edgetone}{RGB}{83,99,102}
\definecolor{unit}{RGB}{238,193,143}
% The three visible faces use the original PlotNeuralNet Box anchors.
\newcommand{\faces}[2]{%
  \draw[face,fill=#2!46] (#1-nearsouthwest)--(#1-nearsoutheast)--
    (#1-nearnortheast)--(#1-nearnorthwest)--cycle;
  \draw[face,fill=#2!21] (#1-nearnorthwest)--(#1-nearnortheast)--
    (#1-farnortheast)--(#1-farnorthwest)--cycle;
  \draw[face,fill=#2!32] (#1-nearsoutheast)--(#1-farsoutheast)--
    (#1-farnortheast)--(#1-nearnortheast)--cycle;}
% The single darker plane at the right is the appended Sobel channel.
\newcommand{\sobelplane}[1]{%
  \draw[face,fill=edgetone!31] (#1-nearsoutheast)--(#1-farsoutheast)--
    (#1-farnortheast)--(#1-nearnortheast)--cycle;
  \draw[face,fill=edgetone!60]
    ($(#1-nearsouthwest)!.75!(#1-nearsoutheast)$)--(#1-nearsoutheast)--
    (#1-nearnortheast)--($(#1-nearnorthwest)!.75!(#1-nearnortheast)$)--cycle;
  \draw[face,fill=edgetone!40]
    ($(#1-nearnorthwest)!.75!(#1-nearnortheast)$)--(#1-nearnortheast)--
    (#1-farnortheast)--($(#1-farnorthwest)!.75!(#1-farnortheast)$)--cycle;}
\newcommand{\dotsat}[1]{%
  \foreach \y in {-.09,0,.09} \fill[ink] (#1,\y) circle[radius=.4pt];}
""", to_begin(), r"""
\tikzset{line width=.32pt,line join=round,
  face/.style={draw=ink!90},
  every node/.style={draw=none,text=black,font=\footnotesize,inner sep=.35pt},
  slice/.style={draw=ink!72,line width=.26pt},
  flow/.style={draw=ink,-{Stealth[length=1.25mm,width=1.05mm]},line width=.43pt},
  layer/.style={font=\footnotesize\bfseries},
  detail/.style={font=\scriptsize},
  neuron/.style={circle,draw=ink,fill=unit!75,minimum size=1.36mm,inner sep=0pt}}
\node[layer] at (.49,.91) {RGB};
\node at (.49,.58) {$3{\times}66{\times}200$};
\node[layer] at (.49,-.57) {Fixed Sobel};
\node at (.49,-.90) {$1{\times}66{\times}200$};
""",
             feature_map("rgb", 1.74, .74, .66, .73, .2, 3, "inputtone"),
             feature_map("edge", 1.74, -.74, .66, .73, .09, 1, "edgetone"),
             feature_map("stack", 3.27, 0, 1.64, 1.46, .36, 4, "inputtone"),
             r"""
\draw[flow] (1.74,.21)--(1.74,-.21);
\draw[flow] (2.05,.74)--(2.28,.74)--(2.74,.21);
\draw[flow] (2.05,-.74)--(2.28,-.74)--(2.74,-.21);
\node[layer] at (3.27,-1.43) {Concat.};
\node at (3.27,-1.79) {$4{\times}66{\times}200$};
\node at (.99,-1.43) {Layer};
\node at (.99,-1.79) {Output size};
\node[detail] at (.99,-2.13) {Kernel, stride};
\node[detail] at (.99,-2.45) {Activation};
"""]
    # Spatial resolution contracts as channel depth grows. Dimensions below
    # the schematic blocks come from the forward pass, not the drawing scale.
    right = 3.81
    for i, (layer, shape, _) in enumerate(stages[:5]):
        x = 4.95 + i * 1.66
        channels, height, width = shape
        thickness = .15 + channels / 103
        h = .125 + .225 * height ** .5
        d = .235 + .098 * width ** .5
        half = thickness / 2 + .193 * d
        size = r"{\times}".join(map(str, shape))
        k, stride = layer.kernel_size[0], layer.stride[0]
        parts.extend([
            rf"\draw[flow] ({right:.3f},0)--({x-half-.065:.3f},0);",
            feature_map(f"conv{i+1}", x, 0, h, d, thickness, round(channels / 9), "maptone"),
            rf"\node[layer] at ({x:.2f},-1.43) {{Conv {i+1}}};",
            rf"\node at ({x:.2f},-1.79) {{\({size}\)}};",
            rf"\node[detail] at ({x:.2f},-2.13) {{\({k}{{\times}}{k},\ s{{=}}{stride}\)}};",
            rf"\node[detail] at ({x:.2f},-2.45) {{ELU}};",
        ])
        right = x + half + .065

    parts.extend([rf"\draw[flow] ({right:.3f},0)--(12.74,0);", r"""
\draw[fill=maptone!42] (12.81,-.89) rectangle (13.01,.89);
\foreach \y in {-.79,-.69,-.59,-.49,-.39,.39,.49,.59,.69,.79}
   \draw[slice] (12.81,\y)--(13.01,\y);
\dotsat{12.91}
\node[layer] at (12.91,-1.43) {Flatten};
""", rf"\node at (12.91,-1.79) {{\({stages[5][1][0]}\)}};"])
    # A few explicit neurons and ellipses denote fully connected layers.
    for i, (_, shape, _) in enumerate(stages[6:9]):
        x = 14.04 + i * 1.05
        parts.append(rf"\draw[flow] ({x-.87:.2f},0)--({x-.22:.2f},0);")
        for j in range(3 - i):
            y = .255 + j * .215
            parts.append(rf"\node[neuron] at ({x:.2f},{y:.3f}) {{}};")
            parts.append(rf"\node[neuron] at ({x:.2f},{-y:.3f}) {{}};")
        parts.extend([
            rf"\dotsat{{{x:.2f}}}",
            rf"\node[layer] at ({x:.2f},-1.43) {{FC {i+1}}};",
            rf"\node at ({x:.2f},-1.79) {{\({shape[0]}\)}};",
            rf"\node[detail] at ({x:.2f},-2.45) {{ELU}};",
        ])
    parts.extend([r"""
\draw[flow] (16.32,0)--(17.07,0);
\node[circle,draw=ink,fill=ink,minimum size=1.6mm,inner sep=0pt] at (17.23,0) {};
\node at (17.23,.44) {$\hat{y}$};
\node[layer] at (17.23,-1.43) {Linear};
\node at (17.23,-1.79) {$1$};
\node[detail] at (17.23,.77) {Steering};

""", rf"\node at (9.33,1.025) {{{total:,} trainable parameters}};", to_end()])
    return "\n".join(line.rstrip() for line in "\n".join(parts).splitlines()).strip() + "\n"


def render(source, keep_pdf):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "-output-directory", tmp, str(source)], cwd=ROOT, check=True)
        pdf = Path(tmp) / source.with_suffix(".pdf").name
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to", "4200" if keep_pdf else "3000",
                        str(pdf), str(source.with_suffix(""))], check=True)
        if keep_pdf:
            shutil.copyfile(pdf, source.with_suffix(".pdf"))


if __name__ == "__main__":
    source = FIGURES / "nvidia_sobel_cnn.tex"
    source.write_text(diagram(trace()), encoding="utf-8")
    render(source, keep_pdf=True)
    if "--system" in sys.argv:
        render(FIGURES / "system.tex", keep_pdf=False)
