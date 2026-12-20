"""Render Figure A.2. Usage: python make_figure_a2.py [OUTPUT_DIR]"""

import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import SymLogNorm
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from cling_shrinkage_figs import D, K, RATES, draw


FONTS = Path(__file__).resolve().parents[3] / "benchmarks" / "real_gbm" / "fonts"
WIDTH, HEIGHT = 720, 658
DARK, DIM, GRID, BORDER = "#151D25", "#3C4753", "#D7DFE6", "#B5C2CF"
FACTORS = (1, 5, 10, 15, 20, 25, 30)
NORM = SymLogNorm(linthresh=0.01, linscale=0.9, vmin=-100, vmax=100, base=10)
CMAP = colormaps["RdBu_r"].resampled(1024)


def render(target):
    samples = {name: draw(rate) for name, rate in RATES.items()}
    for weight in ("Regular", "Bold", "Medium"):
        pdfmetrics.registerFont(TTFont(weight, str(FONTS / f"Roboto-{weight}.ttf")))
    c = Canvas(str(target), pagesize=(WIDTH, HEIGHT), pageCompression=1, invariant=1)
    c.setTitle("Figure A.2 | Global shrinkage and loading magnitudes in CLING")
    c.setAuthor("CLING")

    def text(x, y, label, size, font="Regular", color=DARK, align="left", angle=0):
        c.saveState()
        c.translate(x, HEIGHT - y)
        c.rotate(angle)
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](0, 0, label)
        c.restoreState()

    def line(x, y, x2, y2, color=DIM, width=0.8):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, HEIGHT - y, x2, HEIGHT - y2)

    def point(x, y, view, color):
        c.setFillColor(HexColor(color))
        if view == 0:
            c.circle(x, HEIGHT - y, 2.38, fill=1, stroke=0)
        else:
            c.rect(x - 2.25, HEIGHT - y - 2.25, 4.5, 4.5, fill=1, stroke=0)

    def header(x, y, letter, title):
        text(x, y, letter, 17, "Bold")
        text(x + 22, y, title, 15.2, "Bold")

    header(19, 25, "a", "Cumulative global precision")
    text(703, 25, "View 1 (solid, circles)      View 2 (dashed, squares)", 11.4, color=DIM, align="right")
    left, right, top, bottom = 75, 699, 42, 241

    def tx(k):
        return left + (k - 0.55) / (K - 0.1) * (right - left)

    def ty(power):
        return bottom - (power + 1) / 15.35 * (bottom - top)

    for power in range(0, 15, 2):
        y = ty(power)
        line(left, y, right, y, GRID, 0.6)
        text(left - 17, y + 4, "10", 11.4, color=DIM, align="right")
        text(left - 16, y - 1.6, str(power), 8, "Medium", DIM)
    for k in FACTORS:
        x = tx(k)
        line(x, top, x, bottom, GRID, 0.55)
        line(x, bottom, x, bottom + 3, DIM, 0.7)
        text(x, bottom + 16, str(k), 11.5, color=DIM, align="center")
    line(left, bottom, right, bottom)
    line(left, top, left, bottom)
    text(25, (top + bottom) / 2, "Global precision γ", 12.4, "Medium", angle=90, align="center")
    text((left + right) / 2, bottom + 34, "Factor index", 12, "Medium", align="center")

    for name, color, y in (("strong", "#D62728", 62), ("mild", "#1F77B4", 82)):
        for view, gamma in enumerate(samples[name][0]):
            c.saveState()
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(1.95)
            c.setLineJoin(1)
            if view:
                c.setDash([5, 3.8])
            path = c.beginPath()
            coords = [(tx(i + 1), ty(np.log10(g))) for i, g in enumerate(gamma)]
            for i, (x, v) in enumerate(coords):
                (path.moveTo if i == 0 else path.lineTo)(x, HEIGHT - v)
            c.drawPath(path, stroke=1, fill=0)
            c.restoreState()
            for x, v in coords:
                point(x, v, view, color)
        line(89, y, 115, y, color, 1.9)
        point(102, y, 0, color)
        text(123, y + 4, name.capitalize() + " shrinkage", 11.7, "Medium")
        text(223, y + 4, f"Gamma(3, {RATES[name]:g})", 11.7)
        text(316, y + 4, f"E[δ] = {3 / RATES[name]:.1f}", 11.7)

    width, height = 300, 111
    cw, ch = width / K, height / D
    for letter, x0, name in (("b", 59, "mild"), ("c", 399, "strong")):
        header(x0, 305, letter, f"Loadings under {name} shrinkage")
        for view, y0 in enumerate((320, 448)):
            weights = samples[name][1][view]
            if not np.all((weights >= NORM.vmin) & (weights <= NORM.vmax)):
                raise ValueError("Loading outside the shared colour scale")
            colors = CMAP(NORM(weights))
            for i, j in np.ndindex(weights.shape):
                c.setFillColorRGB(*colors[i, j, :3])
                c.rect(x0 + j * cw, HEIGHT - y0 - (i + 1) * ch, cw + 0.16, ch + 0.16, fill=1, stroke=0)
            c.setLineWidth(0.48)
            c.setStrokeColor(HexColor(BORDER))
            c.rect(x0, HEIGHT - y0 - height, width, height, fill=0, stroke=1)
            for k in (1, 5, 10, 15):
                y = y0 + (k - 0.5) * ch
                text(x0 - 7, y + 3.3, str(k), 10.4, color=DIM, align="right")
                line(x0 - 3, y, x0, y, DIM, 0.6)
            if letter == "b":
                text(25, y0 + height / 2, f"View {view + 1} features", 11.8, "Medium", align="center", angle=90)
            if view == 1:
                for k in FACTORS:
                    x = x0 + (k - 0.5) * cw
                    line(x, y0 + height, x, y0 + height + 3, DIM, 0.65)
                    text(x, y0 + height + 16, str(k), 11, color=DIM, align="center")
        text(x0 + width / 2, 591, "Factor index", 11.8, "Medium", align="center")

    text(379, 613, "Loading weight", 12.3, "Medium", align="center")
    x0, width, y0, height = 88, 582, 620, 12
    for i in range(500):
        c.setFillColorRGB(*CMAP((i + 0.5) / 500)[:3])
        c.rect(x0 + i * width / 500, HEIGHT - y0 - height, width / 500 + 0.18, height, fill=1, stroke=0)
    c.setStrokeColor(HexColor(BORDER))
    c.setLineWidth(0.5)
    c.rect(x0, HEIGHT - y0 - height, width, height, fill=0, stroke=1)
    for k in (-100, -10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100):
        x = x0 + width * float(NORM(k))
        line(x, y0 + height, x, y0 + height + 3.5, DIM, 0.65)
        text(x, y0 + height + 16, f"{k:g}".replace("-", "−"), 11.3, color=DIM, align="center")
    c.showPage()
    c.save()


if __name__ == "__main__":
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "out/figures")
    output.mkdir(parents=True, exist_ok=True)
    render(output / "Figure_A2.pdf")
