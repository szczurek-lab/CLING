"""Generate all seven simulation figures from the controlled per-seed records.

Bars use arithmetic means and sample standard deviations across returned fits.
The brackets use the same paired comparisons as Tables B.2 and B.3. All marks
are vector artwork, with typography and dimensions matching the paper.
"""

import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
from matplotlib import colormaps, colors
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent


ALL = "cling cling_mgp cling_ard mofa muvi pca mojitoo multigrate".split()
BASE = [ALL[0]] + ALL[3:]
LAB = dict(
    zip(ALL, ["CLING", "CLING-MGP", "CLING-ARD", "MOFA", "MuVI", "PCA", "MOJITOO", "Multigrate"])
)
COL = dict(
    zip(
        ALL,
        ["#D62728", "#7F7F7F", "#C7C7C7", "#1F77B4", "#9467BD", "#BCBD22", "#2CA02C", "#17BECF"],
    )
)
ink = "#172634"
muted = "#465968"
grid = "#D8E0E5"
white = "#FFFFFF"

W = 960
SCALE = (178 / 25.4 * 72) / W
TITLES = {
    "1": "Linear simulations",
    "2": "Robustness and sample size",
    "B3": "Feature recovery and fitting time",
    "B4": "Precision and recall under stress and scaling",
    "B5": "Fitting time and sampled peak resident memory",
    "B6": "MOFA generator simulations",
    "D20": "Sensitivity to the retention threshold",
}

linear = [
    ("Number of factors", "Planted K", 13, ["5", "15", "20", "25"]),
    ("Noise level", "Noise SD", 21, ["0.5", "0.6", "1", "1.5"]),
    ("Loading sparsity", "Sparsity", 25, ["0.5", "0.65", "0.7", "0.8"]),
]
mofagen = [
    ("Number of factors", "Planted K", 1, ["5", "15", "20", "25"]),
    ("Noise level", "Noise scale", 5, ["0.75", "1.25", "1.5", "2"]),
    ("Loading sparsity", "Sparsity", 9, ["0.65", "0.7", "0.8", "0.85"]),
]
stress = [
    ("Heavy-tailed noise", "Degrees of freedom", 29, ["10", "5", "3", "1"]),
    ("Correlated factors", "AR(1) correlation", 33, ["0.2", "0.6", "0.8", "0.9"]),
    ("Unequal noise", "Log-SNR spread", 37, ["1", "2", "2.5", "3"]),
    ("Sample size", "Samples", 17, ["500", "1,000", "2,000", "4,000"]),
]
metrics = [
    ("K_eff", "Estimated K"),
    ("var_expl_total", "Variance explained"),
    ("factor_recovery", "Spearman |ρ|"),
    ("loading_jaccard", "Feature Jaccard"),
]


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


class _Results:
    """Summarise the per-seed rows without imputing failures or undefined scores."""

    def __init__(self, path):
        groups = defaultdict(dict)
        self.planted = {}
        self.means = {}
        self.deviations = {}
        self.retained = {}
        for row in _read(path):
            condition = int(row["condition"][1:])
            method = row["method"]
            seed = int(row["seed"])
            group = groups[condition, method]
            if seed in group:
                raise ValueError(f"Duplicate observation for {condition}, {method}, seed {seed}")
            group[seed] = row
            k = int(row["true_K"])
            if self.planted.setdefault(condition, k) != k:
                raise ValueError(f"Inconsistent planted factor count for {condition}")
            if method == "cling":
                self.retained[condition, seed] = int(row["K_eff"])

        fields = [name for name, _ in metrics] + [
            "loading_precision",
            "loading_recall",
            "loading_f1",
            "fit_seconds",
            "peak_MiB",
        ]
        for (condition, method), group in groups.items():
            if set(group) != set(range(25)):
                raise ValueError(f"Expected 25 unique seeds for {condition}, {method}")
            for name in fields:
                key = (condition, method, name)
                values = [
                    float(row[name])
                    for row in group.values()
                    if row["status"] == "returned" and row[name] != ""
                ]
                # No embedding is available for MOJITOO under Cauchy noise.
                # Multigrate does not provide linear feature loadings.
                missing = (condition, method) == (32, "mojitoo") or (
                    method == "multigrate" and name.startswith("loading_")
                )
                if len(values) != (0 if missing else 25) or not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid or incomplete scores for {key}")
                self.means[key] = st.mean(values) if values else None
                self.deviations[key] = st.stdev(values) if values else None

    def mean(self, condition, method, metric):
        return self.means[condition, method, metric]

    def sd(self, condition, method, metric):
        return self.deviations[condition, method, metric]


def _brackets(results, comparisons):
    """Check that the plotted comparator and the paired tests use the same inputs."""
    fields = {"Spearman": "factor_recovery", "Jaccard": "loading_jaccard"}
    expected = {
        (first + offset, field): figure
        for figure, groups in [("1", linear), ("2", stress)]
        for _, _, first, _ in groups
        for offset in range(4)
        for field in fields.values()
    }
    brackets = {}
    for row in comparisons:
        i, metric = int(row["condition"][1:]), fields[row["metric"]]
        key = (i, metric)
        if key in brackets or row["figure"] != expected.get(key):
            raise ValueError(f"Duplicate or unexpected bracket for {key}")
        if row["reference"] != "cling" or int(row["n_pairs"]) != 25:
            raise ValueError(f"Invalid paired comparison for {key}")
        methods = ALL if row["figure"] == "1" else BASE
        other = max(
            (m for m in methods if m != "cling" and results.mean(i, m, metric) is not None),
            key=lambda m: results.mean(i, m, metric),
        )
        if row["comparator"] != other:
            raise ValueError(f"Bracket for {key} must compare CLING to {other}")
        for method, name in [("cling", "CLING_mean"), (other, "comparator_mean")]:
            if not math.isclose(
                float(row[name]), results.mean(i, method, metric), rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(f"Figure and test means differ for {key}, {method}")
        q = float(row["q_BH"])
        tier = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
        if not 0 <= q <= 1 or row["star"] != tier:
            raise ValueError(f"Inconsistent significance marker for {key}")
        brackets[key] = (other, tier)
    if brackets.keys() != expected.keys():
        raise ValueError(f"Missing comparisons for {expected.keys() - brackets.keys()}")
    return brackets


def _counts(path, results):
    """Validate the shared bar for the three lowest positive thresholds by seed."""
    counts = {}
    for row in _read(path):
        i, seed, cut = int(row["condition"][1:]), int(row["seed"]), float(row["threshold_pct"])
        if (i, seed, cut) in counts:
            raise ValueError(f"Duplicate retention record for {i}, {seed}, {cut}")
        counts[i, seed, cut] = int(row["retained"])

    data = defaultdict(list)
    for _, _, first, _ in linear:
        for i in range(first, first + 4):
            for seed in range(25):
                if not all(counts[i, seed, c] == results.retained[i, seed] for c in (0.25, 0.5, 1)):
                    raise ValueError(f"The shared threshold bar is invalid for {i}, seed {seed}")
                for cut in (1, 2, 5):
                    data[i, cut].append(counts[i, seed, cut])
    return data


class _Page:
    """Draw in top-left page coordinates with the same scale for all seven PDFs."""

    def __init__(self, destination, which, height):
        self.height = height
        self.cv = Canvas(
            str(destination / f"Figure_{which}.pdf"),
            pagesize=(W * SCALE, height * SCALE),
            invariant=True,
            pageCompression=1,
            initialFontName="sans",
            initialFontSize=12,
        )
        self.cv.setTitle(TITLES[which])
        self.cv.setAuthor("CLING")
        self.cv.scale(SCALE, SCALE)
        self.rect(0, 0, W, height, white)

    def save(self):
        self.cv.showPage()
        self.cv.save()

    def text(self, x, y, s, size=12, weight=False, col=ink, al="l", angle=0, limit=None):
        s = str(s)
        font = "bold" if weight else "sans"
        if limit is not None:
            if pdfmetrics.stringWidth(s, font, size) > limit + 1:
                raise ValueError(f"Label exceeds available width: {s}")
        self.cv.saveState()
        self.cv.translate(x, self.height - y)
        self.cv.rotate(angle)
        self.cv.setFont(font, size)
        self.cv.setFillColor(HexColor(col))
        {"c": self.cv.drawCentredString, "l": self.cv.drawString, "r": self.cv.drawRightString}[al](
            0, 0, s
        )
        self.cv.restoreState()

    def line(self, x, y, xx, yy, col=grid, w=0.8, dash=None):
        self.cv.saveState()
        self.cv.setLineWidth(w)
        self.cv.setStrokeColor(HexColor(col))
        self.cv.setDash(dash or [])
        self.cv.line(x, self.height - y, xx, self.height - yy)
        self.cv.restoreState()

    def rect(self, x, y, w, h, col):
        self.cv.setFillColor(HexColor(col))
        self.cv.rect(x, self.height - y - h, w, h, fill=1, stroke=0)

    def legend(self, methods, y):
        sizes = [pdfmetrics.stringWidth(LAB[m], "sans", 13.7) + 24 for m in methods]
        gap = 19
        start = (W - sum(sizes) - gap * (len(sizes) - 1)) / 2
        for m, w in zip(methods, sizes):
            self.rect(start, y - 9.5, 17, 9, COL[m])
            self.text(start + 22, y, LAB[m], 13.7)
            start += w + gap

    def bracket(self, x1, x2, ytop, tier):
        if not x1 < x2:
            raise ValueError("Invalid bracket positions")
        self.line(x1, ytop, x2, ytop, ink, 0.96)
        for x in (x1, x2):
            self.line(x, ytop, x, ytop + 4.4, ink, 0.96)
        if tier == "ns":
            self.text((x1 + x2) / 2, ytop - 3, tier, 11.8, False, ink, "c")
        else:
            self.text((x1 + x2) / 2, ytop + 0.42, tier, 13.2, True, ink, "c")


def _multipanel(mode, destination, results, brackets):
    robust = mode == "2"
    alt = mode == "B6"
    groups = stress if robust else mofagen if alt else linear
    methods = BASE if robust else ALL
    active = metrics[2:] if robust else metrics
    heights = [157, 157] if robust else [101, 130, 123, 123]
    vgap = 16 if robust else 12
    left = 56
    right = 5
    gap = 16
    w = (W - left - right - (len(groups) - 1) * gap) / len(groups)
    y0 = 26
    end = y0 + sum(heights) + vgap * (len(heights) - 1)
    page = _Page(destination, mode, end + 72)
    for col, (title, label, first, xt) in enumerate(groups):
        x = left + (w + gap) * col
        gw = w / 4
        page.text(x + w / 2, 15, title, 14.4, True, al="c")
        for row, (metric, yl) in enumerate(active):
            ph = heights[row]
            top = y0 + sum(heights[:row]) + vgap * row
            bottom = top + ph
            isk = metric == "K_eff"
            isj = metric == "loading_jaccard"
            isv = metric == "var_expl_total"
            upper = 32 if isk else 1.035 if isv else (1.06 if alt else 1.23 if robust else 1.30)
            yt = [0, 10, 20, 30] if isk else [0, 0.25, 0.5, 0.75, 1]

            def Y(y):
                return bottom - ph * y / upper

            if robust and col == 0:
                page.rect(x + 3 * gw, top, gw, ph, "#EFF3F5")
            for v in yt:
                page.line(x, Y(v), x + w, Y(v), grid, 0.65)
                if col == 0:
                    page.text(
                        x - 5,
                        Y(v) + 4.15,
                        str(v) if isk or v in (0, 1) else f"{v:.2f}".rstrip("0"),
                        12.0,
                        False,
                        muted,
                        "r",
                    )
            if col == 0:
                page.text(
                    14, top + ph / 2, yl, 13.0 if not isv else 12.2, True, ink, "c", 90, ph + 7
                )
            for ii, tick in enumerate(xt):
                i = first + ii
                center = x + gw * (ii + 0.5)
                use = [m for m in methods if not (m == "multigrate" and (isj or isk))]
                bw = gw * 0.83 / len(use)
                centres = {}
                extrema = []
                for j, m in enumerate(use):
                    v = results.mean(i, m, metric)
                    sd = results.sd(i, m, metric)
                    xc = center + (j - (len(use) - 1) / 2) * bw
                    centres[m] = xc
                    if v is None:
                        page.text(xc, bottom - 5, "×", 12.5, True, "#166727", "c")
                        continue
                    if not (v + sd <= upper and v - sd >= 0):
                        raise ValueError(f"Bar outside axis limits for {i}, {m}, {metric}")
                    page.rect(xc - 0.44 * bw, Y(v), bw * 0.88, bottom - Y(v), COL[m])
                    if sd > 0:
                        page.line(xc, Y(v + sd), xc, Y(v - sd), "#21303D", 0.78)
                    extrema.append(Y(v + sd))
                if (i, metric) in brackets:
                    other, tier = brackets[i, metric]
                    yb = min(min(extrema), Y(1)) - 9
                    if yb < top + 9:
                        raise ValueError(f"Bracket outside axis limits for {i}, {metric}")
                    page.bracket(centres["cling"], centres[other], yb, tier)
                if isk:
                    yk = Y(results.planted[i])
                    page.line(
                        center - gw * 0.46, yk, center + gw * 0.46, yk, "#111921", 1.05, [3, 2]
                    )
                if row == len(active) - 1:
                    page.text(center, bottom + 16, tick, 12.6, False, ink, "c")
            if not isk:
                page.line(x, Y(1), x + w, Y(1), "#53626A", 0.8, [3, 2.4])
            page.line(x, top, x, bottom, muted, 0.85)
            page.line(x, bottom, x + w, bottom, ink, 0.88)
            if row == len(active) - 1:
                page.text(x + w / 2, bottom + 35, label, 13.1, False, ink, "c")
    page.legend(methods, end + 64)
    page.save()


def _heat(fig, destination, results):
    lin = fig == "B3"
    groups = linear if lin else stress
    methods = ALL if lin else BASE

    def colour(x, time):
        if x is None:
            return "#E8EDF0", muted
        v = (math.log10(x) + 1.4) / 4.4 if time else (x - 0.2) / 0.8
        rgba = colormaps["viridis"](min(1.0, max(0.0, v)))
        # Choose the more legible text color using the background luminance.
        rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
        luminance = sum(c * w for c, w in zip(rgb, (0.2126, 0.7152, 0.0722)))
        return colors.to_hex(rgba), "#000000" if luminance > math.sqrt(
            0.05 * 1.05
        ) - 0.05 else white

    tiles = (
        [
            ("F1", "loading_f1"),
            ("Precision", "loading_precision"),
            ("Recall", "loading_recall"),
            ("Fitting time, seconds", "fit_seconds"),
        ]
        if lin
        else [("Precision", "loading_precision"), ("Recall", "loading_recall")]
    )
    page = _Page(destination, fig, 500 if lin else 415)

    def key(x, y, time=False):
        vals = [0.05, 1, 10, 100, 1000] if time else [0.2, 0.4, 0.6, 0.8, 1]
        w = 275
        for j in range(120):
            v = 10 ** (-1.4 + 4.4 * j / 119) if time else 0.2 + 0.8 * j / 119
            page.rect(x + j * w / 120, y, w / 120 + 0.18, 10, colour(v, time)[0])
        for val in vals:
            p = (math.log10(val) + 1.4) / 4.4 if time else (val - 0.2) / 0.8
            page.text(x + p * w, y + 25, f"{val:g}", 11.7, False, muted, "c")

    for n, (title, fld) in enumerate(tiles):
        timed = fld == "fit_seconds"
        xl = 3 + (n % 2) * 485 if lin else 6
        yt = 15 + int(n / 2) * 230 if lin else 15 + n * 185
        x = xl + (79 if lin else 91)
        ww = 388 if lin else 854
        cw = ww / (4 * len(groups))
        ch = 20.6 if lin else 21
        page.text(xl, yt, title, 14.5, True)
        for jj, (a1, a2, first, ticks) in enumerate(groups):
            letter = (
                [
                    ["K", "Noise SD", "Sparsity"],
                    ["Heavy tails (df)", "AR(1) correlation", "Log-SNR spread", "Sample size"],
                ][not lin]
            )[jj]
            page.text(x + cw * (4 * jj + 2), yt + 14, letter, 12.2, True, muted, "c")
            for k, tx in enumerate(ticks):
                tx0 = x + cw * (4 * jj + k)
                page.text(tx0 + cw / 2, yt + 30, tx, 11.8, False, muted, "c")
                for i, m in enumerate(methods):
                    y = yt + 39 + i * ch
                    v = results.mean(first + k, m, fld)
                    bg, fg = colour(v, timed)
                    if jj == k == 0:
                        page.text(
                            x - 6, y + ch * 0.67, LAB[m], 11.8 if lin else 13.2, False, ink, "r"
                        )
                    page.rect(tx0, y, cw + 0.04, ch + 0.05, bg)
                    if v is None:
                        z = "—"
                    elif timed:
                        z = f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"
                    else:
                        z = f"{v:.2f}" if lin else f"{v:.3f}"
                    page.text(
                        tx0 + cw / 2,
                        y + ch * 0.67,
                        z,
                        11.8 if lin else 12.5,
                        False,
                        fg,
                        "c",
                        limit=cw - 1,
                    )
            if jj:
                page.line(
                    x + 4 * jj * cw,
                    yt + 38,
                    x + 4 * jj * cw,
                    yt + 39 + ch * len(methods),
                    white,
                    2.1,
                )
    if lin:
        page.text(32, 470, "Feature score", 12.2, True)
        key(151, 461)
        page.text(497, 470, "Time (s, log scale)", 12.2, True)
        key(640, 461, True)
    else:
        page.text(247, 386, "Feature score", 13, True)
        key(380, 377)
    page.save()


def _cost(destination, results):
    page = _Page(destination, "B5", 330)
    for j, (key, label, ticks, lo, hi) in enumerate(
        [
            ("fit_seconds", "Fitting time (seconds)", [0.1, 1, 10, 100, 1000, 10000], 0.023, 28000),
            (
                "peak_MiB",
                "Peak resident memory (MiB)",
                [200, 300, 500, 1000, 1500, 2000],
                175,
                2500,
            ),
        ]
    ):
        x = 53 + 476 * j
        w = 422
        bottom = 255
        top = 28
        page.text(x + w / 2, 16, label, 14.5, True, al="c")

        def Y(v):
            return bottom - (bottom - top) * math.log(v / lo) / math.log(hi / lo)

        for val in ticks:
            page.line(x, Y(val), x + w, Y(val))
            page.text(x - 7, Y(val) + 4, f"{val:,}", 12, False, muted, "r")
        for k, tx in enumerate(stress[-1][3]):
            center = x + w * (k + 0.5) / 4
            bw = 14.5
            for z, m in enumerate(BASE):
                mid = center + (z - 2.5) * bw
                a = results.mean(17 + k, m, key)
                s = results.sd(17 + k, m, key)
                if not lo < a - s <= a + s < hi:
                    raise ValueError(f"Error bar outside log-axis limits for {m}, {tx}, {key}")
                page.rect(mid - bw * 0.427, Y(a), bw * 0.854, bottom - Y(a), COL[m])
                page.line(mid, Y(a + s), mid, Y(a - s), ink, 1)
                for v in [a + s, a - s]:
                    page.line(mid - 2.2, Y(v), mid + 2.2, Y(v), ink, 0.9)
            page.text(center, bottom + 17, tx, 13, False, ink, "c")
        page.line(x, top, x, bottom, ink)
        page.line(x, bottom, x + w, bottom, ink)
        page.text(x + w / 2, 293, "Sample size", 13.5, False, ink, "c")
    page.legend(BASE, 321)
    page.save()


def _threshold(destination, results, data):
    page = _Page(destination, "D20", 270)
    colours = ["#BC303B", "#E78560", "#F4BF8B"]
    for j, (ttl, desc, b, txts) in enumerate(linear):
        x = 45 + j * 310
        w = 287
        bot = 198

        def Y(v):
            return bot - v * 5.45

        page.text(x + w / 2, 16, ttl, 15, True, al="c")
        for k in (0, 5, 10, 15, 20, 25, 30):
            page.line(x, Y(k), x + w, Y(k))
            page.text(x - 5, Y(k) + 4.1, k, 12.3, False, muted, "r")
        if not j:
            page.text(15, 114, "Retained factors", 13.8, True, ink, "c", 90)
        for k, tx in enumerate(txts):
            mid = x + w * (k + 0.5) / 4
            i = b + k
            for h, cut in enumerate([1.0, 2.0, 5.0]):
                vals = data[i, cut]
                xc = mid + (h - 1) * 15
                av, sd = st.mean(vals), st.stdev(vals)
                page.rect(xc - 6.7, Y(av), 13.4, bot - Y(av), colours[h])
                if sd:
                    page.line(xc, Y(av + sd), xc, Y(av - sd), ink, 1)
                    for z in [av + sd, av - sd]:
                        page.line(xc - 3, Y(z), xc + 3, Y(z), ink)
            ty = Y(results.planted[i])
            page.line(mid - 28, ty, mid + 28, ty, ink, 1, [3, 2])
            page.text(mid, bot + 17, tx, 13.4, False, ink, "c")
        page.line(x, 29, x, bot, ink)
        page.line(x, bot, x + w, bot, ink)
        page.text(x + w / 2, bot + 37, desc, 13.5, al="c")
    for a0, txt, col in zip([213, 439, 531], ["0.25%, 0.5% and 1%", "2%", "5%"], colours):
        page.rect(a0, 252, 22, 10, col)
        page.text(a0 + 29, 262, txt, 13.7)
    page.line(628, 257, 659, 257, ink, 1.4, [4, 3])
    page.text(665, 262, "Planted K", 13.7)
    page.save()


def render(destination: Path, comparisons=None, data_dir: Path = HERE) -> None:
    """Write all seven PDFs. Reuse table computations if available."""
    if comparisons is None:
        from .statistics_sim import figure_comparisons

        comparisons = figure_comparisons(data_dir / "attempts.csv")

    results = _Results(data_dir / "attempts.csv")
    brackets = _brackets(results, comparisons)
    counts = _counts(data_dir / "retention.csv", results)
    destination.mkdir(parents=True, exist_ok=True)
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, suffix in (("sans", ""), ("bold", "-Bold")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"DejaVuSans{suffix}.ttf")))

    _multipanel("1", destination, results, brackets)
    _multipanel("2", destination, results, brackets)
    _heat("B3", destination, results)
    _heat("B4", destination, results)
    _cost(destination, results)
    _multipanel("B6", destination, results, brackets)
    _threshold(destination, results, counts)
