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
    to_Conv("input", 66, 3, to="(0,0,0)", width=1.4, height=36, depth=24, caption="Input"),
    to_Conv("conv1", 33, 16, offset="(2.8,0,0)", to="(input-east)", width=2, height=30, depth=20, caption="Conv1"),
    to_connection("input", "conv1"),
    to_Conv("conv2", 17, 32, offset="(2.8,0,0)", to="(conv1-east)", width=2.7, height=24, depth=16, caption="Conv2"),
    to_connection("conv1", "conv2"),
    to_Conv("conv3", 9, 64, offset="(2.8,0,0)", to="(conv2-east)", width=3.5, height=18, depth=12, caption="Conv3"),
    to_connection("conv2", "conv3"),
    to_Pool("pool", offset="(2.8,0,0)", to="(conv3-east)", width=1.6, height=11, depth=8, caption="AvgPool"),
    to_connection("conv3", "pool"),
    to_Conv("fc", 1, 64, offset="(3.2,0,0)", to="(pool-east)", width=2.4, height=9, depth=8, caption="Flatten+FC"),
    to_connection("pool", "fc"),
    to_Conv("angle", 1, 1, offset="(3,0,0)", to="(fc-east)", width=1.2, height=7, depth=6, caption="Angle"),
    to_connection("fc", "angle"),
    # Tensor shapes under each block for a paper-ready annotated diagram.
    r"\node[font=\scriptsize] at ([yshift=-55pt]input-south) {$3\times66\times200$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]conv1-south) {$16\times33\times100$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]conv2-south) {$32\times17\times50$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]conv3-south) {$64\times9\times25$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]pool-south) {$64\times3\times10$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]fc-south) {$1920\to64$};",
    r"\node[font=\scriptsize] at ([yshift=-55pt]angle-south) {$1$};",
    to_end(),
]

tex_path = OUTPUT / "cnn_architecture.tex"
tex_path.write_text("\n".join(arch), encoding="utf-8")
print(f"Saved: {tex_path}")

if shutil.which("pdflatex"):
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", str(OUTPUT), str(tex_path)],
        cwd=ROOT,
        check=True,
    )
    print(f"Saved: {OUTPUT / 'cnn_architecture.pdf'}")
else:
    print("Install MiKTeX and run this script again to generate a vector PDF.")

print("Layer shapes: 3x66x200 -> 16x33x100 -> 32x17x50 -> 64x9x25 -> 64x3x10 -> 1920 -> 64 -> 1")
