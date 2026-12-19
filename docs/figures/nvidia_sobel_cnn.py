"""Draw the deployed architecture with PlotNeuralNet and verify tensor shapes.

Clone PlotNeuralNet beside this repository and install the project requirements
and LaTeX. Run: python docs/figures/nvidia_sobel_cnn.py
PNG serves the GitHub README; PDF preserves vector geometry for papers.
Add --system to also compile the system diagram.
"""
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
    parts = [to_head("../PlotNeuralNet").replace("border=8pt", "border=5pt"), r"""
\usepackage{amsmath}
\usetikzlibrary{calc}
\definecolor{ink}{RGB}{38,43,47}
\definecolor{maptone}{RGB}{87,135,173}
\definecolor{inputtone}{RGB}{92,149,136}
\definecolor{edgetone}{RGB}{91,98,105}
\definecolor{unit}{RGB}{194,139,84}
\newcommand{\faces}[2]{%
  \draw[face,fill=#2!44] (#1-nearsouthwest)--(#1-nearsoutheast)--
    (#1-nearnortheast)--(#1-nearnorthwest)--cycle;
  \draw[face,fill=#2!18] (#1-nearnorthwest)--(#1-nearnortheast)--
    (#1-farnortheast)--(#1-farnorthwest)--cycle;
  \draw[face,fill=#2!30] (#1-nearsoutheast)--(#1-farsoutheast)--
    (#1-farnortheast)--(#1-nearnortheast)--cycle;}
\newcommand{\sobelplane}[1]{%
  \draw[face,fill=edgetone!38] (#1-nearsoutheast)--(#1-farsoutheast)--
    (#1-farnortheast)--(#1-nearnortheast)--cycle;
  \draw[face,fill=edgetone!54]
    ($(#1-nearsouthwest)!.75!(#1-nearsoutheast)$)--(#1-nearsoutheast)--
    (#1-nearnortheast)--($(#1-nearnorthwest)!.75!(#1-nearnortheast)$)--cycle;
  \draw[face,fill=edgetone!33]
    ($(#1-nearnorthwest)!.75!(#1-nearnortheast)$)--(#1-nearnortheast)--
    (#1-farnortheast)--($(#1-farnorthwest)!.75!(#1-farnortheast)$)--cycle;}
""", to_begin(), r"""
\tikzset{line width=.38pt,line join=round,
  every node/.style={draw=none,text=ink,font=\small,inner sep=.6pt},
  face/.style={draw=ink!85},
  slice/.style={draw=ink!65,line width=.28pt},
  flow/.style={draw=ink,-{Stealth[length=1.6mm,width=1.25mm]},line width=.6pt},
  section/.style={anchor=west,font=\small\bfseries},
  layer/.style={font=\small\bfseries},
  detail/.style={font=\footnotesize},
  operation/.style={draw=ink!65,fill=white,minimum width=2.1cm,
                    minimum height=.48cm,font=\footnotesize,align=center}}
\node[section] at (.05,2.95) {(a) Fixed edge channel};
\node[section] at (5.25,2.95) {(b) Convolutional feature extractor};
\node[detail,anchor=east] at (17.75,2.95) {No spatial padding};
""",
             feature_map("rgb",1.25,1.65,1.12,1.22,.27,3,"inputtone"),
             feature_map("edge",1.25,-.90,.60,.90,.10,1,"edgetone"),
             feature_map("stack",3.95,1.65,1.43,1.45,.48,4,"inputtone"),
             r"""
\node at (1.25,2.58) {RGB};
\node[detail] at (1.25,.69) {$3\times66\times200$};
\draw[flow] (1.25,.49)--(1.25,.23);
\node[operation] (sobelop) at (1.25,-.02) {Grayscale + Sobel};
\draw[flow] (1.25,-.27)--(1.25,-.41);
\node at (1.25,-1.55) {Edge magnitude};
\node[detail] at (1.25,-1.88) {$1\times66\times200$};
\draw[flow] (1.75,1.65)--(3.37,1.65);
\draw[flow] (1.73,-.90)--(3.12,-.90)--(3.12,1.05)--(3.42,1.05);
\node[layer] at (3.95,.30) {Concat.};
\node[detail] at (3.95,-.07) {$4\times66\times200$};
\node[detail,align=left,anchor=west] at (.03,-2.43)
  {$G_x=K_x*I_{\mathrm{gray}},\quad G_y=K_y*I_{\mathrm{gray}}$};
\node[detail,align=left,anchor=west] at (.03,-2.88)
  {$E=\operatorname{clip}(\sqrt{G_x^2+G_y^2},0,1)$};
\node[detail,align=left,anchor=west,text=ink!75] at (.03,-3.43)
  {Fixed kernels; replicate padding};
\node[detail,align=left,anchor=west,text=ink!75] at (.03,-3.78)
  {Tensor dimensions: $C\times H\times W$};
"""]
    right=4.55
    xs=[6.10,8.60,11.10,13.60,16.10]
    for i,(layer,shape,_) in enumerate(stages[:5]):
        x=xs[i]
        channels,h,w=shape
        thickness=.23+channels/110
        height=.20+.23*h**.5
        depth=.25+.102*w**.5
        half=thickness/2+.193*depth
        size=r"\times".join(map(str,shape))
        k,stride=layer.kernel_size[0],layer.stride[0]
        parts.extend([
            rf"\draw[flow] ({right:.3f},1.65)--({x-half-.08:.3f},1.65);",
            feature_map(f"conv{i+1}",x,1.65,height,depth,thickness,round(channels/8),"maptone"),
            rf"\node[layer] at ({x:.2f},.30) {{Conv {i+1}}};",
            rf"\node at ({x:.2f},-.07) {{\({size}\)}};",
            rf"\node[detail] at ({x:.2f},-.43) {{\({k}\times{k},\ s={stride}\)}};",
            rf"\node[detail,text=maptone!90!black] at ({x:.2f},-.77) {{ELU}};",
        ])
        right=x+half+.08
    parts.extend([rf"\draw[flow] ({right:.3f},1.65)--(17.50,1.65)--(17.50,-1.17)--(6.10,-1.17)--(6.10,-2.20);",
                  r"""
\node[section] at (7.45,-1.70) {(c) Steering regression};
""", feature_map("flat",6.1,-2.92,1.25,.18,.16,1,"maptone"),
                  r"""
\node[layer] at (6.10,-3.88) {Flatten};
\node at (6.10,-4.23) {$1152$};
"""])
    previous=6.35
    for i,(_,shape,_) in enumerate(stages[6:9]):
        x=[8.60,11.10,13.60][i]
        height=[1.50,1.17,.75][i]
        parts.extend([
            rf"\draw[flow] ({previous:.2f},-2.92)--({x-.37:.2f},-2.92);",
            feature_map(f"fc{i+1}",x,-2.92,height,.26,.29,1,"unit"),
            rf"\node[layer] at ({x:.2f},-3.88) {{FC {i+1}}};",
            rf"\node at ({x:.2f},-4.23) {{\({shape[0]}\) + ELU}};",
        ])
        previous=x+.37
    parts.extend([r"""
\draw[flow] (13.97,-2.92)--(15.25,-2.92);
\node[operation,minimum width=1.20cm,minimum height=.62cm] at (15.95,-2.92) {Linear};
\draw[flow] (16.65,-2.92)--(17.39,-2.92);
\node at (17.65,-2.92) {$\hat{y}$};
\node[layer] at (15.95,-3.88) {Output};
\node at (15.95,-4.23) {$1$};
\node[detail,text=ink!75,anchor=west] at (.03,-4.23) {252,819 trainable parameters};
""",to_end()])
    return "\n".join(line.rstrip() for line in "\n".join(parts).splitlines()).strip()+"\n"

def render(source, keep_pdf):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "-output-directory", tmp, str(source)], cwd=ROOT, check=True)
        pdf = Path(tmp) / source.with_suffix(".pdf").name
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to", "3400" if keep_pdf else "3000",
                        str(pdf), str(source.with_suffix(""))], check=True)
        shutil.copyfile(pdf, source.with_suffix(".pdf"))


if __name__ == "__main__":
    source = FIGURES / "nvidia_sobel_cnn.tex"
    source.write_text(diagram(trace()), encoding="utf-8")
    render(source, keep_pdf=True)
    if "--system" in sys.argv:
        render(FIGURES / "system.tex", keep_pdf=False)
