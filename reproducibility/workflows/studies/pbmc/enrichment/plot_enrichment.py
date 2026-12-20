"""Draw the two-factor PBMC panel from the complete reference enrichment tests."""

import argparse
from pathlib import Path

import matplotlib
from matplotlib.font_manager import findfont
import numpy as np
import pandas as pd
from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


PATHWAYS = [
    ("TNF-alpha Signaling via NF-kB", "TNFA/NF-κB SIGNALING"),
    ("Inflammatory Response", "INFLAMMATORY RESPONSE"),
    ("IL-6/JAK/STAT3 Signaling", "IL6/JAK/STAT3"),
    ("Interferon Gamma Response", "INTERFERON γ RESP."),
    ("Interferon Alpha Response", "INTERFERON α RESP."),
    ("Complement", "COMPLEMENT"),
    ("Allograft Rejection", "ALLOGRAFT REJECTION"),
    ("IL-2/STAT5 Signaling", "IL2/STAT5 SIGNALING"),
]
THEMES = [
    (0, 3, "NF-κB /\ninflam.", "#de8f4e", "#df7d29"),
    (3, 5, "IFN", "#678bad", "#4c78a8"),
    (5, 8, "compl. /\nadaptive", "#71a96b", "#54a24b"),
]


def values_for_panel(results):
    paths = sorted((results / "factors").glob("factor-*.csv"))
    if len(paths) != 12:
        raise ValueError("Expected 12 retained factors")
    frames = []
    terms = [key for key, _ in PATHWAYS]
    for k, path in enumerate(paths, 1):
        frame = pd.read_csv(path, float_precision="round_trip")
        if not (
            frame.factor.eq(k).all()
            and len(frame) == 31
            and frame.term.nunique() == 31
            and set(terms) <= set(frame.term)
            and frame.fdr_q.between(0, 1).all()
            and np.isfinite(frame.NES).all()
        ):
            raise ValueError(f"Invalid factor file {path.name}")
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    if not (
        df.term.nunique() == 31
        and df.seed.nunique() == 1
        and df.perm_seed.eq(0).all()
        and df.permutations.eq(10000).all()
    ):
        raise ValueError("Expected one reference fit with 31 eligible sets per factor")
    shown = df[df.term.isin(terms) & df.fdr_q.lt(0.05)]
    cols = sorted(shown.factor.unique())
    if len(cols) != 2:
        raise ValueError(f"The two-factor panel requires two qualifying factors, found {cols}")
    return cols, shown.set_index(["factor", "term"]).NES.to_dict()


def draw(results, target):
    cols, vals = values_for_panel(results)
    labels, themes = PATHWAYS, THEMES
    for k, font in [("regular", "DejaVu Sans"), ("bold", "DejaVu Sans:weight=bold")]:
        pdfmetrics.registerFont(TTFont(k, findfont(font)))
    W, H = 396, 342
    c = Canvas(str(target), pagesize=(W, H), pageCompression=1, invariant=1)
    c.setTitle(f"PBMC RNA loading enrichment for CLING factors {cols[0]} and {cols[1]}")
    c.setAuthor("CLING")
    black = "#111111"
    white = "#ffffff"
    grey = "#e5e5e5"

    def color(s):
        return HexColor(s) if isinstance(s, str) else s

    def rect(x, y, w, h, co):
        c.setFillColor(color(co))
        c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def line(x, y, x1, y1, w=0.65):
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(black))
        c.line(x, H - y, x1, H - y1)

    def txt(x, y, s, size=9, bold=False, align="center", fg=black, rot=0):
        f = "bold" if bold else "regular"
        c.saveState()
        c.translate(x, H - y)
        c.rotate(rot)
        c.setFont(f, size)
        c.setFillColor(color(fg))
        x0 = -pdfmetrics.stringWidth(s, f, size) * dict(left=0, center=0.5, right=1)[align]
        c.drawString(x0, -size * 0.345, s)
        c.restoreState()

    def border(x, y, w, h):
        c.setStrokeColor(HexColor(black))
        c.setLineWidth(0.68)
        c.rect(x, H - y - h, w, h, fill=0, stroke=1)

    cmap = matplotlib.colormaps["RdBu_r"]

    def tone(v):
        return Color(*cmap(float(0.5 + v / 5))[:3])

    x0, y0 = 154, 26
    strip = 24
    dx = 76
    dy = 33
    h = 8 * dy
    xx = x0 + strip
    txt(W / 2, 11, "CLING PBMC immune programs — Hallmark NES (q < 0.05)", 11.2)
    rect(x0, y0, strip + 2 * dx, h, grey)
    for start, end, title, co, fg in themes:
        rect(x0 + 2.5, y0 + start * dy, strip - 5, (end - start) * dy, co)
        lines = title.splitlines()
        for k, s in enumerate(lines):
            txt(
                x0 + strip / 2 + (k - (len(lines) - 1) / 2) * 8.6,
                y0 + (start + end) / 2 * dy,
                s,
                8.0,
                True,
                fg=white,
                rot=90,
            )
        for i in range(start, end):
            cy = y0 + (i + 0.5) * dy
            txt(x0 - 8, cy, labels[i][1], 8.75, True, "right", fg)
            line(x0 - 3.5, cy, x0, cy)
    for j, k in enumerate(cols):
        x = xx + j * dx
        for i, (term, _) in enumerate(labels):
            if (k, term) in vals:
                v = vals[k, term]
                shade = tone(v)
                rect(x, y0 + i * dy, dx, dy, shade)
                s = f"{v:+.1f}"
                txt(x + dx / 2, y0 + (i + 0.5) * dy, s, 10.4, True, fg=white)
        line(x + dx / 2, y0 + h, x + dx / 2, y0 + h + 3.5)
        txt(x + dx / 2, y0 + h + 15, "f" + str(k), 10.5)
    border(x0, y0, strip + 2 * dx, h)
    txt(xx + dx, y0 + h + 36, "CLING factor", 10.2)
    cx = x0 + strip + 2 * dx + 12
    cy = y0 + 28
    ch = h - 56
    for b in range(256):
        rect(cx, cy + ch * b / 256, 10, ch / 256 + 0.06, tone(2.5 - 5 * b / 255))
    border(cx, cy, 10, ch)
    for n in [2, 1, 0, -1, -2]:
        y = cy + ch * (0.5 - n / 5)
        line(cx + 10, y, cx + 13, y)
        txt(cx + 16, y, str(n).replace("-", "−"), 8.8, False, "left")
    txt(cx + 37, cy + ch / 2, "NES", 10, False, rot=90)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    draw(args.results, args.figure)
