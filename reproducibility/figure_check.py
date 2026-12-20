"""Compare the artwork readers see, independently of PDF creation dates and object IDs."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter


def read_artwork(path):
    if path.suffix.lower() == ".png":
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
            page = Image.new("RGB", image.size, "white")
            page.paste(rgba, mask=rgba.getchannel("A"))
            return (), np.asarray(page)
    try:
        import pymupdf as pdf
    except ImportError:  # PyMuPDF 1.23
        import fitz as pdf
    with pdf.open(path) as doc:
        if len(doc) != 1:
            raise ValueError(f"{path.name}: expected a single-page figure")
        page = doc[0]
        labels = page.get_text().split()
        pix = page.get_pixmap(dpi=144, colorspace=pdf.csRGB, alpha=False)
        return labels, np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def outside_neighbours(a, b):
    """Residual after allowing a one-pixel displacement of anti-aliased edges."""
    size = (3, 3, 1)
    return np.maximum(a - maximum_filter(b, size), minimum_filter(b, size) - a)


def check_figure(produced, reference):
    produced, reference = Path(produced), Path(reference)
    if produced.read_bytes() == reference.read_bytes():
        return "identical bytes"
    text, actual = read_artwork(produced)
    expected, target = read_artwork(reference)
    if text != expected:
        raise ValueError(f"{produced.name}: figure text differs from {reference.name}")
    if np.array_equal(actual, target):
        return "identical rendering"
    # FreeType versions affect Matplotlib's tight bounding boxes by fractions
    # of a point. Pad the outer margin, without rescaling any plotted data.
    h, w = np.maximum(actual.shape[:2], target.shape[:2])
    if max(abs(x - y) for x, y in zip(actual.shape, target.shape)) > 1:
        raise ValueError(f"{produced.name}: dimensions {actual.shape} differ from {target.shape}")
    a, b = [np.pad(x, ((0, h-x.shape[0]), (0, w-x.shape[1]), (0, 0)),
                   constant_values=255).astype(np.int16) for x in (actual, target)]
    residual = np.maximum(0, np.maximum(outside_neighbours(a, b), outside_neighbours(b, a))).max(axis=2)
    # Check local changes too: a missing mark may occupy very little of a page.
    tiles = np.add.reduceat(residual, np.arange(0, h, 24), axis=0)
    tiles = np.add.reduceat(tiles, np.arange(0, w, 24), axis=1)
    mean, peak = residual.mean(), tiles.max() / (24 * 24)
    summary = f"mean residual {mean:.3f}, peak tile {peak:.3f} (0–255)"
    if mean > 0.5 or peak > 8:
        raise ValueError(f"{produced.name}: artwork differs from {reference.name} ({summary}). "
                         "Check inputs and rendering environment.")
    return f"within rendering tolerance ({summary})"
