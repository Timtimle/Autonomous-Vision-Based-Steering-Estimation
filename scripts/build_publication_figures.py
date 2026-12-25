"""Rebuild the publication edition, without touching legacy assets or training."""
import numpy as np

from scripts import figure_evidence as ev
from scripts.figure_evidence import OUT
from scripts.figure_style import Plate, BLUE, INK, MINT, MUTED, OCHRE, PALE, TEAL, WHITE


def system():
    p = Plate(112)
    p.panel(2, 4, "a", "Camera to steering")
    p.box(2, 14, 22, 15, "Simulator", "telemetry", INK, WHITE)
    p.box(29, 14, 33, 15, "Decode + crop", "RGB 200 × 66 / 255")
    p.box(68, 8, 31, 11, "Preserve RGB")
    p.box(68, 24, 31, 13, "Grayscale", "Fixed Sobel E", TEAL, MINT)
    p.box(105, 14, 23, 15, "Join", "[R, G, B, E]")
    p.box(133, 14, 29, 15, "CNN output", "Clip s to [−1, 1]")
    p.arrow((24, 21.5), (29, 21.5))
    p.text(26.5, 11, "Frame", MUTED, 8.5, align="center")
    p.line(62, 21.5, 65, 21.5, MUTED, lw=.8)
    for y in (13.5, 30.5):
        p.arrow((65, 21.5), (65, y), (68, y))
        p.arrow((99, y), (102, y), (102, 21.5), (105, 21.5))
    p.arrow((128, 21.5), (133, 21.5))
    p.panel(22, 44, "b", "Target speed and throttle")
    p.box(22, 50, 41, 15, "Throttle / brake", "Clip 0.25 (target − v)", INK, WHITE)
    p.box(69, 50, 26, 15, "Limit rise", "5 mph/s")
    p.box(101, 50, 26, 15, "Lag cap", "13 mph")
    p.box(133, 50, 26, 15, "Map |s|", "Interpolate")
    p.arrow((147.5, 29), (147.5, 50))
    p.arrow((133, 57.5), (127, 57.5))
    p.arrow((101, 57.5), (95, 57.5))
    p.arrow((69, 57.5), (63, 57.5))
    p.arrow((13, 29), (13, 57.5), (22, 57.5))
    p.text(15, 34, "Speed v", MUTED, 8.5)
    p.arrow((32, 65), (32, 72), (8, 72), (8, 29), color=TEAL)
    p.text(14, 69, "Throttle", TEAL, 8.6)
    p.arrow((147.5, 40), (163, 40), (163, 78), (3.5, 78), (3.5, 29), color=TEAL)
    p.text(99, 74.5, "Steering command s", TEAL, 8.6)
    p.panel(2, 85, "c", "Target before lag and rise limits")
    p.text(162, 85, "STUCK only logs a warning", MUTED, 8.6, align="right")
    x, y = ev.control()
    p.rect(2, 90, 160, 8, PALE)
    for j, (title, values) in enumerate([("Absolute steering", x), ("Target (mph)", y)]):
        p.text(4, 94+j*8, title, bold=True)
        for i, v in enumerate(values):
            p.text(44+i*15.5, 94+j*8, f"{v:.2f}" if not j else f"{v:g}", align="center")
    p.line(2, 106, 162, 106)
    return p


def features(trace):
    p = Plate(81)
    titles = ["Camera frame", "Retained region", "RGB input", "|Gx|", "|Gy|", "Magnitude E"]
    for i, (img, title) in enumerate(zip(trace.planes, titles)):
        x = 2 + 54.5*(i % 3)
        p.panel(x, 4 if i < 3 else 39, "abcdef"[i], title)
        y = 8 if i < 3 else 43
        a = p.photo(x, y, 51, img)
        if i == 0:
            for color, width in ((INK, 1.9), (WHITE, 1.05)):
                a.axhline(trace.row-.5, color=color, lw=width, ls=(0, (4/width, 2/width)))
        if i in (1, 2):
            p.text(x, 31, ("Rows 40–159", "200 × 66 px, RGB / 255")[i-1], MUTED, 8.7)
    p.line(2, 64, 162, 64)
    p.text(2, 69, "Gray = 0.299 R + 0.587 G + 0.114 B")
    p.text(84, 69, "Gx = Kx * Gray      Gy = Ky * Gray")
    p.text(2, 76, "E = clip(√(Gx² + Gy²), 0, 1)")
    p.text(84, 76, "Shared display scale [0, 1]", MUTED)
    return p


def recovery():
    views, y, offset, dx = ev.recovery()
    p = Plate(73)
    titles = ["Left camera", "Center camera", "Right camera", "Original center",
              f"Shift {abs(dx)} px left", "Flip shifted view"]
    rules = [f"y + {offset:.2f}", "y", f"y − {offset:.2f}", "y", "y + 0.01 Δx", "−(y + 0.01 Δx)"]
    for i, img in enumerate(views):
        x, top = 2 + 54.5*(i % 3), 32*(i//3)
        p.panel(x, top+4, "abcdef"[i], titles[i])
        p.photo(x, top+8, 51, img)
        p.text(x, top+29, f"{rules[i]} = {y[i]:+.2f}".replace("-", "−"), BLUE, 9.2)
    p.line(2, 65, 162, 65)
    p.text(2, 69, "Center shift   p = 0.7,  Δx in [−16, 16] px", MUTED)
    p.text(79, 69, "Flip   p = 0.5", MUTED)
    p.text(162, 69, "Final clip   [−1, 1]", MUTED, align="right")
    return p


def architecture(t):
    def shape(s):
        return " × ".join(f"{v:,}" for v in s)

    p = Plate(121)
    p.panel(2, 4, "a", "Fixed feature construction")
    p.text(162, 4, "Tensor order   C × H × W", MUTED, align="right")
    p.box(2, 15, 36, 15, "Normalized RGB", shape(t.planes[2].transpose(2, 0, 1).shape), INK, WHITE)
    p.box(48, 9, 60, 10, "Retain RGB unchanged", color=TEAL, fill=MINT)
    p.box(48, 24, 60, 13, "Grayscale + fixed Sobel", "E   "+shape((1, *t.shape[1:])), TEAL, MINT)
    p.box(118, 15, 44, 15, "Join [R, G, B, E]", shape(t.shape), INK, WHITE)
    p.line(38, 22.5, 43, 22.5, MUTED, lw=.8)
    for y in [14, 30.5]:
        p.arrow((43, 22.5), (43, y), (48, y))
        p.line(108, y, 113, y, MUTED, lw=.8)
    p.line(113, 14, 113, 30.5, MUTED, lw=.8)
    p.arrow((113, 22.5), (118, 22.5))
    p.panel(2, 43, "b", "Convolutional encoder")
    p.text(162, 43, "No padding   ·   No pooling", MUTED, align="right")
    p.panel(2, 81, "c", "Regression head")
    p.text(162, 81, "Linear output before clipping", MUTED, align="right")
    for i, (layer, dims, count) in enumerate(t.layers):
        col, row = i % 5, i//5
        x, y = 2+33*col, 48+38*row
        title = f"Conv {i+1}" if not row else ("Flatten", "FC 1", "FC 2", "FC 3", "Output")[col]
        p.rect(x, y, 28, 26, PALE if count else WHITE, BLUE if count else MUTED)
        center = x+14
        p.text(center, y+4, title, BLUE if count else INK, 9.2, True, "center")
        p.text(center, y+10, shape(dims), INK, 9, align="center")
        if not row:
            k = layer.kernel_size[0]
            op = f"{k} × {k}   s{layer.stride[0]}   ELU"
        else:
            op = "Reshape" if not count else ("Linear" if i == 9 else "ELU")
        p.text(center, y+16, op, MUTED, 8.5, align="center")
        p.text(center, y+22, f"{count:,} params", MUTED, 8.5, align="center")
        if col < 4:
            p.arrow((x+28, y+13), (x+33, y+13))
    p.text(2, 117, "s = stride    ·    FC = fully connected", MUTED)
    p.text(162, 117, f"{t.total:,} trainable parameters", BLUE, 9.3, True, "right")
    return p


def partitions(roles):
    p = Plate(94)
    p.panel(2, 4, "a", "Consecutive recording blocks")
    p.text(162, 4, "Independent split per track", MUTED, align="right")
    colors = dict(train=(PALE, BLUE), val=(TEAL, WHITE), test=(INK, WHITE))
    for j, name in enumerate(("Lake", "Mountain")):
        y = 10 + j*9
        p.text(2, y+4, name, bold=True)
        for i, role in enumerate(roles):
            x = 22+7*i
            fc, color = colors[role]
            p.rect(x, y, 6.5, 8, fc)
            p.text(x+3.25, y+4, str(i), color, 8.6, True, "center")
    p.panel(2, 35, "b", "Within each block")
    p.box(2, 41, 46, 13, "Trim both ends", "30 rows per end")
    p.box(57, 41, 46, 13, "Filter by speed", "Keep ≥ 1 mph")
    p.box(112, 41, 50, 13, "Keep row assignment", "Then select views")
    for x in [48, 103]:
        p.arrow((x, 47.5), (x+9, 47.5))
    p.panel(2, 61, "c", "Camera views per retained row")
    for i, (role, label) in enumerate(zip(colors, ["Training", "Validation", "Test"])):
        x = 2+i*54
        fc, color = colors[role]
        p.rect(x, 66, 52, 8, fc)
        p.text(x+26, 70, f"{label}   ·   {roles.count(role)} blocks", color, 9, True, "center")
        p.text(x+26, 80, "3 views   (left, center, right)" if not i else "1 view   (center)",
               align="center")
        ids = ", ".join(str(k) for k, r in enumerate(roles) if r == role)
        p.text(x+26, 86, "All remaining blocks" if not i else "Blocks " + ids,
               MUTED, 8.6, align="center")
    p.line(2, 91, 162, 91)
    return p


def training(hist, selected):
    p = Plate(78)
    epochs = [r["epoch"] for r in hist]
    best = selected[-1]
    for i, (letter, title) in enumerate([("a", "Training objective"), ("b", "Validation MAE")]):
        x = 2 + 81*i
        p.panel(x, 4, letter, title)
        ax = p.axes(x+14, 18, 62, 46)
        ax.grid(axis="y", color="#D4DDE3", lw=.55)
        ax.set_axisbelow(True)
        ax.axvline(best["epoch"], color=MUTED, lw=.8, ls="--")
        curves = [("train_loss", "Smooth L1", BLUE, "-", "o")] if not i else [
            ("mae", "Overall", BLUE, "-", "o"), ("balanced_mae", "Balanced", TEAL, "--", "s"),
            ("turn_mae", "Turn", OCHRE, "-.", "^")]
        for key, name, color, ls, marker in curves:
            line, = ax.plot(epochs, [r[key] for r in hist], color=color, label=name, ls=ls,
                            marker=marker, ms=3.2, mew=0, markevery=3)
            ev.require(np.array_equal(line.get_ydata(), [r[key] for r in hist]), key)
        key = "balanced_mae" if i else "train_loss"
        ax.scatter(best["epoch"], best[key], s=25, facecolor=WHITE, edgecolor=INK, zorder=5)
        ax.set(xlim=(.6, len(hist)+.4), xlabel="Epoch", xticks=[1, 5, 10, 15, 20, 24],
               ylim=(.18, .42) if i else (.10, .20),
               yticks=np.arange(.20, .41, .05) if i else np.arange(.10, .201, .02))
        ax.legend(loc="lower center", bbox_to_anchor=(.47, 1.02), borderaxespad=0,
                  ncol=3, columnspacing=.9, handlelength=1.9, handletextpad=.4, fontsize=8.6)
        if not i:
            ax.text(best["epoch"]-.7, .184, f"Epoch {best['epoch']:.0f}", ha="right", color=MUTED)
    p.text(162, 4, "Normalized steering", MUTED, 8.5, align="right")
    return p


def validation(selected):
    p = Plate(75)
    p.text(2, 5, "Configuration", bold=True)
    p.text(46, 5, "Epoch", bold=True, align="center")
    names = ("Custom RGB", "Custom + Sobel", "Custom + Sobel\n+ recovery", "NVIDIA + Sobel\n+ recovery")
    for i, r in enumerate(selected):
        y = 17+12*i
        p.line(2, y-6, 162, y-6)
        p.text(2, y, names[i], size=8.9)
        p.text(46, y, f"{r['epoch']:.0f}", align="center")
    p.line(2, 59, 162, 59)
    for j, (key, title, start, c, marker) in enumerate([
            ("mae", "Overall", .19, BLUE, "o"), ("turn_mae", "Turn", .29, OCHRE, "^"),
            ("balanced_mae", "Balanced", .21, TEAL, "s")]):
        x = 56+36.5*j
        p.panel(x, 5, "abc"[j], title)
        for k in (0, 1):
            p.text(x+16*k, 63, f"{start+.02*k:.2f}", MUTED, 8.5, align="center")
        for i, r in enumerate(selected):
            y = 17+12*i
            p.line(x, y, x+16, y, MUTED)
            for h in (0, 8, 16):
                p.line(x+h, y-1, x+h, y+1, MUTED)
            v = (r[key]-start)/.02
            ev.require(0 <= v <= 1, key)
            p.ax.plot(x+16*v, y, marker=marker, color=c, ms=5, zorder=4)
            p.text(x+33, y, f"{r[key]:.5f}", c, 8.8, align="right")
    p.text(2, 71, "Validation MAE   ·   Normalized steering", bold=True)
    p.text(162, 71, "Lower is better within each column", MUTED, align="right")
    return p


def paired(results):
    p = Plate(90)
    seeds = sorted(results["control"])
    for i, (title, first, second, ticks) in enumerate([
            ("25% crop", "Control", "Unsharp", [10.1, 10.3, 10.5, 10.7]),
            ("40% crop", "ReLU", "LeakyReLU", [9, 10, 11, 12, 13])]):
        x = 2+82*i
        p.panel(x, 4, "ab"[i], title)
        ax = p.axes(x+17, 17, 58, 38)
        a, b = [np.array([results[c][s] for s in seeds]) for c in ev.PAIRS[2*i:2*i+2]]
        for j, (u, v) in enumerate(zip(a, b)):
            ax.plot([u, v], [j, j], color=MUTED, zorder=1)
        for k, (arr, label, marker, color) in enumerate([
                (a, first, "o", BLUE), (b, second, "D", OCHRE)]):
            ax.scatter(arr, range(len(arr)), marker=marker, color=color,
                       s=28, label=label, zorder=3)
            p.text(x, 75+7*k, label, color, 9, True)
            p.text(x+75, 75+7*k, f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}", align="right")
        ax.set(yticks=range(len(seeds)), yticklabels=[f"Seed {s}" for s in seeds],
               xticks=ticks, ylim=(3.55, -.55), xlim=((10, 10.9) if not i else (9, 13.2)),
               xlabel="Minimum validation MAE")
        ax.grid(axis="x", lw=.55, color="#D4DDE3")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), borderaxespad=0,
                  ncol=2, handlelength=1.1, handletextpad=.45)
        p.line(x, 70, x+76, 70)
    p.text(162, 4, "SullyChen scale", MUTED, 8.7, align="right")
    p.text(82, 87, "Mean ± sample SD across paired seeds", MUTED, 8.6, align="center")
    return p


def frames(historical=False):
    p = Plate(98)
    if historical:
        items = [(f"{kind}-{n}.jpg", f"{label}   ·   {n}")
                 for kind, label in [("road", "Camera"), ("overlay", "Historical road estimate")]
                 for n in ["000430", "000780"]]
    else:
        items = [("031970.jpg", "Lake   ·   Approach"), ("033850.jpg", "Lake   ·   Shoreline"),
                 ("011290.jpg", "Mountain   ·   Descent"), ("022570.jpg", "Mountain   ·   Shadow")]
    for i, (file, title) in enumerate(items):
        x, y = 2+82*(i % 2), 49*(i//2)
        p.panel(x, y+4, "abcd"[i], title)
        p.photo(x, y+8, 78, ev.read_image(file))
    return p


NAMES = ("simulator", "system", "features", "recovery", "architecture", "split",
         "training", "validation", "sullychen", "segmentation")


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    t = ev.trace()
    history, selected, seeds = ev.records()
    figures = (frames(), system(), features(t), recovery(), architecture(t), partitions(ev.split()),
               training(history, selected), validation(selected), paired(seeds), frames(True))
    for name, fig in zip(NAMES, figures, strict=True):
        fig.save(name, out)


if __name__ == "__main__":
    build()
