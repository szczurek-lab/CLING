"""Vector artwork at the final manuscript size for GBM Figures 4–6.

Draw in PDF points from the lower left. Use the DejaVu fonts distributed
with Matplotlib, so no system font or previously published PDF is required.
"""

from io import BytesIO
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF 1.23
    import fitz
import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


class Chart:
    def __init__(self, number, width_mm, height_mm):
        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name, font in [("Sans", "DejaVuSans.ttf"), ("Bold", "DejaVuSans-Bold.ttf")]:
            pdfmetrics.registerFont(TTFont(name, str(fonts / font)))
        self.width, self.height = width_mm * mm, height_mm * mm
        self.stream = BytesIO()
        self.canvas = canvas.Canvas(
            self.stream,
            pagesize=(self.width, self.height),
            invariant=1,
            pageCompression=1,
            initialFontName="Sans",
        )
        self.canvas.setTitle(f"CLING • Figure {number}")
        self.canvas.setAuthor("")

    def label(
        self,
        x,
        y,
        text,
        size,
        color="#12161b",
        weight="Sans",
        anchor="c",
        rot=0,
        sx=0.91,
        maxw=None,
    ):
        width = pdfmetrics.stringWidth(text, weight, size)
        if maxw is not None and width:
            sx = min(sx, maxw / width)
        c = self.canvas
        c.saveState()
        c.translate(x, y)
        c.rotate(rot)
        c.scale(sx, 1)
        c.setFillColor(HexColor(color))
        c.setFont(weight, size)
        c.drawString(-width * {"l": 0, "r": 1, "c": 0.5}[anchor], -size * 0.355, text)
        c.restoreState()

    def line(self, x, y, xx, yy, color="#20242a", lw=0.48, dash=None):
        c = self.canvas
        c.saveState()
        c.setStrokeColor(HexColor(color))
        if dash:
            c.setDash(dash)
        c.setLineWidth(lw)
        c.line(x, y, xx, yy)
        c.restoreState()

    def box(self, x, y, w, h, color):
        if isinstance(color, str):
            self.canvas.setFillColor(HexColor(color))
        else:
            self.canvas.setFillColorRGB(*color)
        self.canvas.rect(x, y, w, h, stroke=0, fill=1)

    def save(self, base, background=None):
        """Generate the PNG from the PDF so both have identical geometry."""
        self.canvas.showPage()
        self.canvas.save()
        pdf = self.stream.getvalue()
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            if background is not None:
                # The boxplot marks are a freshly drawn, unlabelled Matplotlib page.
                data, bounds = background
                with fitz.open(stream=data, filetype="pdf") as source:
                    doc[0].show_pdf_page(
                        fitz.Rect(bounds), source, 0, keep_proportion=False, overlay=False
                    )
                pdf = doc.tobytes(deflate=True)
            base.with_suffix(".pdf").write_bytes(pdf)
            doc[0].get_pixmap(dpi=300).save(str(base.with_suffix(".png")))
