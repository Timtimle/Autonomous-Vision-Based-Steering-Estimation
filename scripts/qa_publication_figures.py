"""Check numerical provenance, exports and print proofs. No network or training."""
import argparse
from io import BytesIO
from pathlib import Path
import re
import tempfile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf
import resvg_py
from matplotlib.font_manager import findfont

from scripts.build_publication_figures import NAMES, build
from scripts.figure_evidence import ROOT, OUT, require, control, records
from scripts.figure_style import FONT, INK, MUTED, TEAL, BLUE, OCHRE, WHITE

DPI = 144
WIDTHS = (89, 160, 183)


def proof(page, mm):
    scale = (mm/25.4*DPI)/page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def check_margin(img, name):
    a = np.array(img.convert("L"))
    require(min(a.shape) > 0 and a.min() < 140 and min(a[0].min(), a[-1].min(),
            a[:, 0].min(), a[:, -1].min()) > 235, f"{name}: blank or cropped")


def check_assets(name, fresh, proofs):
    for ext in ("svg", "pdf", "png"):
        f = OUT / f"{name}.{ext}"
        require(f.stat().st_size and (f.read_text(encoding="utf8") == (fresh/f.name).read_text(encoding="utf8")
                if ext == "svg" else f.read_bytes() == (fresh/f.name).read_bytes()),
                f"{f} differs from a clean build. Rebuild and check dependencies.")
    with Image.open(OUT/f"{name}.png") as img:
        require(min(img.info["dpi"]) >= 599.9 and img.width >= 3873, name)
        check_margin(img, name)
    svg_path = OUT/f"{name}.svg"
    root = ET.parse(svg_path).getroot()
    require(root.findall(".//{*}text"), "missing editable SVG text")
    with pymupdf.open(OUT/f"{name}.pdf") as doc:
        page, = doc
        require(page.get_fonts() and all(doc.extract_font(f[0])[3] for f in page.get_fonts()),
                f"{name}: unembedded font")
        require(abs(page.rect.width*25.4/72 - 164) < .02, name)
        boxes = []
        for block in page.get_text("dict", flags=0)["blocks"]:
            for line in block["lines"]:
                for span in line["spans"]:
                    box = pymupdf.Rect(span["bbox"])
                    require(box in page.rect and span["size"] >= 8.4, (name, span))
                    for other in boxes:
                        overlap = box & other
                        require(overlap.width < 1 or overlap.height < 2, (name, span["text"], other))
                    boxes.append(box)
        require(boxes, name)
        for mm in WIDTHS:
            pdf = proof(page, mm)
            check_margin(pdf, name)
            pdf.save(proofs/f"{name}-{mm}.png", dpi=(DPI, DPI))
        pdf = proof(page, 160)
        pdf.convert("L").save(proofs/f"{name}-gray.png", dpi=(DPI, DPI))
        svg = Image.open(BytesIO(resvg_py.svg_to_bytes(svg_path=str(svg_path),
                              width=pdf.width, dpi=96, background=WHITE))).convert("RGB")
        check_margin(svg, name+" SVG")
        svg.save(proofs/f"{name}-svg.png", dpi=(DPI, DPI))
        diff = abs(np.asarray(pdf, float)-np.asarray(svg.resize(pdf.size), float)).mean()
        require(diff < 14, (name, "PDF/SVG disagreement", diff))
        print(f"{name}: {len(boxes)} text spans, mean PDF/SVG delta {diff:.2f}/255")


def sheet(proofs, key):
    imgs = [Image.open(proofs/f"{name}-{key}.png") for name in NAMES]
    font = ImageFont.truetype(findfont(FONT), 17)
    w = imgs[0].width
    heights = [max(a.height, b.height)+54 for a, b in zip(imgs[::2], imgs[1::2])]
    out = Image.new("RGB", (2*w+54, sum(heights)+18), "#E7EDF1")
    draw = ImageDraw.Draw(out)
    for i, (img, name) in enumerate(zip(imgs, NAMES)):
        x, y = 18+(i % 2)*(w+18), 12+sum(heights[:i//2])
        draw.text((x, y), name.replace("_", " ").capitalize(), font=font, fill=INK)
        out.paste(img, (x, y+26))
        img.close()
    if key == "gray":
        out = out.convert("L")
    out.save(OUT/"qa"/f"contact-{key}.png", dpi=(DPI, DPI))


def check_links():
    for path in (ROOT/"README.md", ROOT/"docs/methodology.md", OUT/"figure_manifest.md"):
        text = path.read_text(encoding="utf8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in link:
                continue
            rel, _, anchor = link.partition("#")
            target = (path.parent/rel).resolve() if rel else path
            require(target.exists(), (path, link))
            if anchor and target.suffix == ".md":
                headers = re.findall("^#+ (.+)$", target.read_text(encoding="utf8"), re.M)
                require(anchor in [re.sub(r"[^\w -]", "", s.lower()).replace(" ", "-")
                                   for s in headers], (path, anchor))
    readme = (ROOT/"README.md").read_text(encoding="utf8")
    for label, row in zip(("Absolute steering", "Target speed (mph)"), control()):
        line, = [s for s in readme.splitlines() if s.startswith("| "+label+" |")]
        require([float(v) for v in line.split("|")[2:-1]] == row, label)
    for r in records()[1]:
        values = [f"{r[k]:.5f}" for k in ("mae", "turn_mae", "balanced_mae")]
        require(any(all(v in line for v in values) and f"| {r['epoch']:.0f} |" in line
                    for line in readme.splitlines()), values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proofs", type=Path, help="Keep individual PNG proofs here")
    parser.add_argument("--figures-only", action="store_true", help="Before updating Markdown")
    args = parser.parse_args()
    for c in (INK, MUTED, TEAL, BLUE, OCHRE):
        rgb = np.array(list(bytes.fromhex(c[1:])))/255
        linear = np.where(rgb < .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        require(1.05/(.05+linear @ [.2126, .7152, .0722]) >= 4.5, c)
    (OUT/"qa").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        proofs = args.proofs or fresh/"proofs"
        proofs.mkdir(parents=True, exist_ok=True)
        build(fresh)
        for name in NAMES:
            check_assets(name, fresh, proofs)
        for key in (*WIDTHS, "gray"):
            sheet(proofs, key)
    if not args.figures_only:
        check_links()
    print("PASS. Inspect contact sheets before publication.")


if __name__ == "__main__":
    main()
