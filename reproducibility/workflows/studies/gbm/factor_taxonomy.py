"""Render the GBM factor classification diagram in Figure C.14 (Matplotlib 3.10.8)."""
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NEUTRAL = ("#cfccc7", "#f5f4f2", "#6b6862")
BATCH = ("#c0552f", "#f7e9e4", "#813317")
BIOLOGICAL = ("#2e7d4f", "#e4eee8", "#1a5537")
PROGRAM = ("#4a78b0", "#e7edf5", "#254671")
RESIDUAL = ("#777777", "#ededed", "#494949")


def render(path):
    width, height = 521.04, 362.64
    fig = Figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    left, right = 134.555, 399.295

    def text(x, y, label, size, colour, weight="normal"):
        ax.text(x, y, label, ha="center", va="center", color=colour,
                fontsize=size, weight=weight)

    def box(x, y, title, *lines, palette=NEUTRAL, w=191.3, h=42.13):
        edge, fill, ink = palette
        neutral = palette == NEUTRAL
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, "round,pad=0,rounding_size=6",
            edgecolor=edge, facecolor=fill, linewidth=1.3 if neutral else 1.7))
        size = 11.5 if neutral else 12.5
        text(x, y + (6.6 if lines else 0), title, size if lines else 13,
             "#26241f" if neutral else edge, "bold")
        for i, line in enumerate(lines):
            text(x, y - (4.3 + i * 9.5 if len(lines) == 2 else 7.3),
                 line, 8.4 if neutral else 8.3, ink)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                     color="#8f8c86", lw=1.5, shrinkA=0, shrinkB=0))

    boxes = [(330, 31.5), (278.67, 42.13), (222.03, 42.13),
             (165.39, 42.13), (106.98, 44.96), (50.34, 37.88)]
    for i, ((a, h), (b, k)) in enumerate(zip(boxes, boxes[1:])):
        start, end = a - h / 2, b + k / 2
        arrow((left, start), (left, end))
        if i >= 2:
            text(left + 14.5, (start + end) / 2, "no", 9.2, "#4b4842", "bold")
            arrow((left + 95.65, a), (right - 76.43, a))
            text((left + right) / 2 + 9.6, a + 10, "yes", 9.2, "#4b4842", "bold")

    box(left, 330, r"Factor $k$", w=103.76, h=31.5)
    box(left, 278.67, r"Adj. $R^2$ vs. each covariate",
        "one-way ANOVA (categorical)", "rank-based regression (continuous)")
    box(left, 222.03, "TSS batch dominates?", r"TSS adj. $R^2$ ≥ 0.10",
        r"and ≥ the highest molecular adj. $R^2$")
    box(left, 165.39, "Molecular-covariate signal?",
        r"adj. $R^2$ ≥ 0.10  and  > TSS")
    box(left, 106.98, "Pathway enrichment?", "Hallmark GSEA on expression",
        r"loadings,  $q$ < 0.05 and |NES| ≥ 1.5", h=44.96)
    box(right, 222.03, "Batch", "technical axis excluded",
        "from biological interpretation", palette=BATCH, w=152.86)
    box(right, 165.39, "Biological", "captures a known",
        "molecular covariate", palette=BIOLOGICAL, w=152.86)
    box(right, 106.98, "Program", "pathway enrichment with",
        r"molecular and TSS adj. $R^2$ < 0.10", palette=PROGRAM, w=152.86)
    box(left, 50.34, "Residual", "no other classification rule met",
        palette=RESIDUAL, h=37.88)
    fig.savefig(path, metadata={"CreationDate": None})


if __name__ == "__main__":
    with rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        render(Path("Figure_C14.pdf"))
