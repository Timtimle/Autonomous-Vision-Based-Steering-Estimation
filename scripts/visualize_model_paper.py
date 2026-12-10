from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PLOT_REPO = ROOT.parent / "PlotNeuralNet"
OUTPUT = ROOT / "outputs"

if not (PLOT_REPO / "pycore" / "tikzeng.py").is_file():
    raise FileNotFoundError(f"Clone PlotNeuralNet beside the project: {PLOT_REPO}")

sys.path.insert(0, str(PLOT_REPO))
from pycore.tikzeng import (  # noqa: E402
    to_head, to_cor, to_begin, to_Conv, to_Pool,
    to_connection, to_end,
)

OUTPUT.mkdir(parents=True, exist_ok=True)

arch = [
    to_head("../PlotNeuralNet"),
    to_cor(),
    to_begin(),

    # Hide default tiny numbers by using empty labels
    to_Conv("input", "", "", to="(0,0,0)", width=1.4, height=36, depth=24, caption=" "),
    to_Conv("conv1", "", "", offset="(3.2,0,0)", to="(input-east)", width=2.0, height=30, depth=20, caption=" "),
    to_connection("input", "conv1"),

    to_Conv("conv2", "", "", offset="(3.2,0,0)", to="(conv1-east)", width=2.6, height=24, depth=16, caption=" "),
    to_connection("conv1", "conv2"),

    to_Conv("conv3", "", "", offset="(3.2,0,0)", to="(conv2-east)", width=3.2, height=18, depth=12, caption=" "),
    to_connection("conv2", "conv3"),

    to_Pool("pool", offset="(3.2,0,0)", to="(conv3-east)", width=1.5, height=11, depth=8, caption=" "),
    to_connection("conv3", "pool"),

    to_Conv("fc", "", "", offset="(3.6,0,0)", to="(pool-east)", width=2.2, height=9, depth=8, caption=" "),
    to_connection("pool", "fc"),

    to_Conv("angle", "", "", offset="(3.2,0,0)", to="(fc-east)", width=1.1, height=7, depth=6, caption=" "),
    to_connection("fc", "angle"),

    # Clean labels below each block
    r"\node[align=center,font=\small] at ([yshift=-45pt]input-south) {Input\\$3\times66\times200$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]conv1-south) {Conv1\\$16\times33\times100$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]conv2-south) {Conv2\\$32\times17\times50$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]conv3-south) {Conv3\\$64\times9\times25$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]pool-south) {AvgPool\\$64\times3\times10$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]fc-south) {Flatten + FC\\$1920 \rightarrow 64$};",
    r"\node[align=center,font=\small] at ([yshift=-45pt]angle-south) {Output\\$1$};",

    to_end(),
]

tex_path = OUTPUT / "cnn_architecture.tex"
tex_path.write_text("\n".join(arch), encoding="utf-8")
print(f"Saved: {tex_path}")

if shutil.which("pdflatex"):
    subprocess.run(
        [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory", str(OUTPUT),
            str(tex_path),
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"Saved: {OUTPUT / 'cnn_architecture.pdf'}")
else:
    print("Install MiKTeX and run again.")