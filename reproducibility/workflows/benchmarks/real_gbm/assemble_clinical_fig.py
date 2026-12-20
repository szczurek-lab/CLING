#!/usr/bin/env python3
"""
assemble_clinical_fig.py -- tile the three GBM clinical panels into one vector
supplement figure (PyMuPDF; no rasterization), for the "Clinical relevance"
subsection of the GBM supplement.

Layout:
    (a) dichotomy     (c) imputation
             (b) survival

Panels are the per-analysis PDFs written by discover.py:
    (a) fig_dichotomy   -- factor-2 two-component GMM split vs G-CIMP
    (b) fig_survival    -- Kaplan-Meier by that split (load-bearing; spans the row)
    (c) fig_imputation  -- IDH MUT/WT factor-2 overlay of the imputed patients

Prerequisite: run discover.py on the representative fit first, so the three
panel PDFs exist under results/summary/discover/:

    python benchmarks/real_gbm/discover.py --method cling --seed 6 --clinical-only

Then:

    pip install pymupdf
    python benchmarks/real_gbm/assemble_clinical_fig.py

Output: results/summary/discover/fig_gbm_clinical.{pdf} -- the file the
supplement caption's \\includegraphics{figures/fig_gbm_clinical} points at.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("PyMuPDF not found -- `pip install pymupdf` in the cling env first.")

_HERE = Path(__file__).resolve().parent

# tag -> (source panel PDF, external panel label)
PANELS = {
    "a": ("fig_dichotomy.pdf", "(a)"),
    "b": ("fig_survival.pdf", "(b)"),
    "c": ("fig_imputation.pdf", "(c)"),
}

PAGE_W, PAGE_H = 540.0, 506.0   # points (72 pt = 1 in)
MARGIN, GUTTER, LABEL_FS = 8.0, 12.0, 11


def _fit(box: "fitz.Rect", src_pdf: Path) -> "fitz.Rect":
    """Rect fitting the source page into box, aspect-preserving, top-left aligned."""
    s = fitz.open(src_pdf)
    r = s[0].rect
    s.close()
    src_ar, box_ar = r.width / r.height, box.width / box.height
    if src_ar > box_ar:
        w = box.width
        h = w / src_ar
    else:
        h = box.height
        w = h * src_ar
    return fitz.Rect(box.x0, box.y0, box.x0 + w, box.y0 + h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--disc-dir", default=str(_HERE / "results" / "summary" / "discover"),
                    type=Path, help="directory holding the discover.py panel PDFs")
    ap.add_argument("--out", default=None, type=Path,
                    help="output PDF (default: <disc-dir>/fig_gbm_clinical.pdf)")
    args = ap.parse_args()

    disc = Path(args.disc_dir)
    out = args.out or (disc / "fig_gbm_clinical.pdf")

    missing = [f for f, _ in PANELS.values() if not (disc / f).exists()]
    if missing:
        sys.exit("missing panel PDF(s): " + ", ".join(missing)
                 + f"\nrun `python {_HERE.name}/discover.py --method cling --seed 6 --clinical-only` first.")

    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)

    top_h = (PAGE_H - 2 * MARGIN - GUTTER) * 0.40
    bot_h = (PAGE_H - 2 * MARGIN - GUTTER) * 0.60
    col_w = (PAGE_W - 2 * MARGIN - GUTTER) / 2
    y_bot = MARGIN + top_h + GUTTER
    boxes = {
        "a": fitz.Rect(MARGIN, MARGIN, MARGIN + col_w, MARGIN + top_h),
        "c": fitz.Rect(MARGIN + col_w + GUTTER, MARGIN, PAGE_W - MARGIN, MARGIN + top_h),
        "b": fitz.Rect(PAGE_W * 0.15, y_bot, PAGE_W * 0.85, y_bot + bot_h),  # spans, centered
    }

    for tag, (fname, label) in PANELS.items():
        box = boxes[tag]
        src = fitz.open(disc / fname)
        page.show_pdf_page(_fit(box, disc / fname), src, 0)
        src.close()
        page.insert_text((box.x0, box.y0 + LABEL_FS), label,
                         fontsize=LABEL_FS, fontname="hebo", color=(0, 0, 0))

    doc.save(out)
    doc.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
