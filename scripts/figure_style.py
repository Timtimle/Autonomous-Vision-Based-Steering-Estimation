"""Shared print geometry. Coordinates in millimetres from the upper left."""
import warnings

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from scripts.figure_evidence import OUT, require

INK, MUTED, BLUE, TEAL, OCHRE = (
    "#152736", "#425464", "#175D91", "#006B60", "#9A4809")
RULE, PALE, MINT, WHITE = "#BAC8D1", "#EAF2F9", "#E4F4F0", "#FFFFFF"
FONT = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans")
            if any(f.name == name for f in font_manager.fontManager.ttflist))
mpl.rcParams.update({
    "font.family": FONT, "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "steering",
    "lines.linewidth": 1.15, "image.composite_image": False,
})
warnings.filterwarnings("error", message="Glyph .*missing.*")


class Plate:
    def __init__(self, height, width=164):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width/25.4, height/25.4), dpi=150)
        self.ax = self.axes(0, 0, width, height)
        self.ax.set(xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x/self.w, 1-(y+h)/self.h, w/self.w, h/self.h])

    def text(self, x, y, s, color=INK, size=9, bold=False, align="left"):
        self.ax.text(x, y, s, color=color, fontsize=size, ha=align, va="center",
                     fontweight="bold" if bold else "normal", linespacing=1.22)

    def panel(self, x, y, key, title):
        self.text(x, y, f"({key})", BLUE, 9.6, True)
        self.text(x+6, y, title, INK, 9.6, True)

    def rect(self, x, y, w, h, fill, edge="none"):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=.7))

    def line(self, x, y, u, v, color=RULE, style="-", lw=.55):
        self.ax.plot([x, u], [y, v], color=color, lw=lw, ls=style, solid_capstyle="butt")

    def arrow(self, *points, color=MUTED):
        for a, b in zip(points[:-2], points[1:-1]):
            self.line(*a, *b, color, lw=.8)
        self.ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(
            arrowstyle="-|>", color=color, lw=.8, shrinkA=0, shrinkB=.4, mutation_scale=9))

    def box(self, x, y, w, h, label, sub="", color=BLUE, fill=PALE):
        self.rect(x, y, w, h, fill, color)
        self.text(x+w/2, y-2.3*bool(sub)+h/2, label, color, 9, True, "center")
        if sub:
            self.text(x+w/2, y+h/2+2.4, sub, INK, 8.6, align="center")

    def photo(self, x, y, w, pixels):
        h = w*pixels.shape[0]/pixels.shape[1]
        a = self.axes(x, y, w, h)
        a.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="none", aspect="auto")
        a.axis("off")
        return a

    def save(self, name, out=OUT):
        self.fig.canvas.draw()
        bounds = self.fig.bbox
        for t in self.fig.findobj(Text):
            if t.get_visible() and t.get_text() and t.axes is not None:
                b = t.get_window_extent()
                require(bounds.contains(b.x0, b.y0) and bounds.contains(b.x1, b.y1),
                        f"{name}: clipped {t.get_text()}")
        for ext, meta in (("svg", {"Date": None}), ("pdf", {"CreationDate": None}), ("png", {})):
            self.fig.savefig(out / f"{name}.{ext}", dpi=600, metadata=meta, facecolor=WHITE)
        svg = out / f"{name}.svg"
        lines = svg.read_text(encoding="utf8").splitlines()
        svg.write_text("\n".join(line.rstrip() for line in lines)+"\n", encoding="utf8", newline="\n")
        plt.close(self.fig)
        print("Rendered", name)
