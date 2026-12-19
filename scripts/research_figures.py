"""Regenerate the empirical figures from committed samples and CSV histories.

Run from the checkout root: python -m scripts.research_figures
The two isolated processes retain each renderer's font and plotting settings.
Architecture and control diagrams are built separately with PlotNeuralNet/TikZ.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for module in ("scripts.image_panels", "scripts.plot_results"):
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
