"""Rebuild Figure C.11 from checked seed-0 fits or a compact export of the plotted points."""
import argparse
import hashlib
import io
import json
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent

NAMES = {"cling": "CLING", "mofa": "MOFA", "muvi": "MuVI", "pca": "PCA",
         "mojitoo-official": "MOJITOO", "multigrate-16": "Multigrate (K=16)",
         "multigrate-10": "Multigrate (K=10)"}
UMAP_OPTIONS = dict(n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean",
                    random_state=42, n_jobs=1)


def scoring():
    """Keep the original scoring dependencies out of the offline drawing path."""
    root = str(HERE.parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from studies.scnmt.scoring import evaluate
    return evaluate


def figure_inputs(run, data):
    """Refuse to mix a new fit, cell order or annotation file with old scores."""
    ev = scoring()
    tables = run / "evaluation/tables"
    verify = json.loads((tables / "verification.json").read_text())
    per_seed = tables / "per_seed.csv"
    ev.check(verify["case"] == "scnmt" and verify["verified_scores"] == 175
             and verify["input_sha"] == data.hashes
             and ev.sha(per_seed) == verify["tables"]["per_seed.csv"],
             "Stale table or annotation input")
    rows = ev.manifest(run, seed=0)
    scored = [r for r in ev.readcsv(per_seed) if int(r["seed"]) == 0]
    ev.check(len(scored) == len(rows) and {r["method"] for r in scored} == set(NAMES),
             "Incomplete seed-0 scores")
    embeds = {}
    for score in scored:
        method = score["method"]
        row = rows[method, 0]
        fit = ev.fit_data(row, data)
        ev.check(score["embedding_sha"] == row["embedding_sha"]
                 and score["native_sha"] == ev.digest(fit.z) and int(score["K"]) == fit.z.shape[1],
                 "Figure input differs from scored fit")
        embeds[method] = (fit.z, row["embedding_sha"])
    return embeds


def group_legend(fig, names, colors, top, columns, title):
    fig.text(0.028, top, title, fontsize=9, weight="bold", ha="left", va="center")
    for i, (name, color) in enumerate(zip(names, colors)):
        row, column = divmod(i, columns)
        x = 0.033 + column * 0.95 / columns
        y = top - 0.027 - row * 0.026
        fig.add_artist(Line2D([x], [y], color=color, marker="o", ms=4.0, linestyle="none",
                              transform=fig.transFigure))
        fig.text(x + 0.012, y, name, fontsize=7.0 if columns == 6 else 7.6, ha="left", va="center")


def project_points(embeds, metadata, project):
    """Only export the displayed labels, palette indices and two plotted coordinates."""
    ev = scoring()
    types = sorted(metadata.celltype_coarse.astype(str).unique())
    embryos = sorted(metadata.embryo.astype(str).unique())
    ev.check((len(types), len(embryos)) == (5, 24), "Unexpected legend size")
    points = dict(
        type_labels=[s.replace("_", " ") for s in types],
        embryo_labels=[s.replace("embryomixed","mixed").replace("_embryo"," emb. ")
                       .replace("PS_VE_","PS/VE ").replace("_"," ") for s in embryos],
        type_index=metadata.celltype_coarse.astype(str).map(dict(zip(types, range(5)))).tolist(),
        embryo_index=metadata.embryo.astype(str).map(dict(zip(embryos, range(24)))).tolist(),
        coordinates={},
    )
    records = []
    for method, name in NAMES.items():
        raw, digest = embeds[method]
        z = raw.astype(np.float32)
        coords = project(**UMAP_OPTIONS).fit_transform(z)
        ev.check(coords.shape == (ev.N, 2) and np.isfinite(coords).all(), "Invalid UMAP output")
        records.append(dict(name=name, input_sha256=digest, rank=z.shape[1], cells=len(z),
                            coords_sha256=ev.digest(coords)))
        points["coordinates"][method] = coords.tolist()
    return points, records


def validate_points(points, reference):
    """Check all seven UMAPs in draw order against the original float32 coordinates."""
    if (set(points) != {"type_labels", "embryo_labels", "type_index", "embryo_index", "coordinates"}
            or set(points["coordinates"]) != set(NAMES)
            or [panel["name"] for panel in reference["panels"]] != list(NAMES.values())):
        raise ValueError("Unexpected Figure C.11 data or panels")
    n = reference["panels"][0]["cells"]
    for key, size in (("type", 5), ("embryo", 24)):
        labels, indices = points[key + "_labels"], points[key + "_index"]
        if (len(labels) != size or not all(isinstance(s, str) and s.strip() for s in labels)
                or len(indices) != n or not all(type(i) is int for i in indices)
                or set(indices) != set(range(size))):
            raise ValueError("Invalid Figure C.11 labels or palette indices for " + key)
    labels = {key: value for key, value in points.items() if key != "coordinates"}
    encoded = json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != (HERE / "groups.sha256").read_text().strip():
        raise ValueError("Figure C.11 legend or group assignments differ from the reference")
    for method, panel in zip(NAMES, reference["panels"]):
        coords = np.asarray(points["coordinates"][method], dtype="<f4")
        if (panel["cells"] != n or coords.shape != (n, 2) or not np.isfinite(coords).all()
                or hashlib.sha256(coords.tobytes()).hexdigest() != panel["coords_sha256"]):
            raise ValueError(f"{method} differs from the reference in coords_sha256")


def draw(points):
    """Keep the same panel positions and cell order for both paths."""
    type_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    embryo_colors = list(plt.get_cmap("tab20").colors) + ["#29334F", "#9F4619", "#72611C", "#006F89"]
    types_by_cell = np.asarray(type_colors, dtype=object)[points["type_index"]]
    embryos_by_cell = np.asarray(embryo_colors, dtype=object)[points["embryo_index"]]
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    fig = plt.figure(figsize=(8.8, 8.35))
    grid = fig.add_gridspec(4, 4, left=0.025, right=0.995, top=0.948, bottom=0.222,
                            wspace=0.065, hspace=0.32)
    positions = [(0, 1), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 2)]
    for (method, name), (row, column) in zip(NAMES.items(), positions):
        coords = np.asarray(points["coordinates"][method], dtype=np.float32)
        pair = []
        for j, (colors, label) in enumerate(((types_by_cell, "Cell type"), (embryos_by_cell, "Embryo"))):
            ax = fig.add_subplot(grid[row, column+j])
            ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=3.0, alpha=0.84,
                       edgecolors="none", rasterized=True)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_axis_off()
            ax.set_title(label, fontsize=7, color="#424242", pad=1)
            pair.append(ax.get_position())
        fig.text((pair[0].x0+pair[1].x1)/2, pair[0].y1+0.020, name, ha="center",
                 va="bottom", fontsize=9.6, weight="bold")
    group_legend(fig, points["type_labels"], type_colors, 0.184, 5, "Cell type")
    group_legend(fig, points["embryo_labels"], embryo_colors, 0.121, 6, "Embryo")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=215, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return buf.getvalue()


def compare(actual, reference):
    """Require the same UMAPs, cell order and options. NPZ container bytes may vary."""
    ev = scoring()
    for key in ("seed", "umap", "version", "sample_order_sha256"):
        ev.check(actual[key] == reference[key], "Different UMAP provenance for " + key)
    ev.check(len(actual["panels"]) == len(reference["panels"]) == len(NAMES), "Missing panel")
    for a, b in zip(actual["panels"], reference["panels"]):
        for key in ("name", "cells", "rank", "coords_sha256"):
            ev.check(a[key] == b[key], f"{a['name']} differs from the reference in {key}")
        if a["input_sha256"] != b["input_sha256"]:
            print(a["name"], "NPZ bytes differ, coordinates match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-data", type=Path, help="Draw from exported coordinates and legend groups")
    mode.add_argument("--export-plot-data", type=Path, help="Export checked plotted points after fitting UMAPs")
    parser.add_argument("--output", type=Path, help="Output PDF for --plot-data")
    parser.add_argument("--check", action="store_true", help="Require reference coordinates and rendering")
    options, extra = parser.parse_known_args()
    if options.plot_data:
        if extra or options.check or not options.output:
            parser.error("Use --plot-data DATA --output PDF for offline rendering")
        points = json.loads(options.plot_data.read_text())
        validate_points(points, json.loads((HERE / "reference.json").read_text()))
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("xb") as dest:
            dest.write(draw(points))
        print(options.output)
        return
    if options.output:
        parser.error("--output requires --plot-data")
    ev = scoring()
    ev.paths(parser)
    args = parser.parse_args()
    from umap import UMAP

    data = ev.cohort(args.data)
    points, records = project_points(figure_inputs(args.run, data), data.cov, UMAP)
    payload = draw(points)
    output = args.run / "evaluation/figures"
    pdf = output / "scnmt_embedding_umap_revision2.pdf"
    info = dict(seed=0, umap=UMAP_OPTIONS, version=version("umap-learn"), panels=records,
                sample_order_sha256=hashlib.sha256("\n".join(data.cov.index).encode()).hexdigest())
    ev.publish(pdf, payload)
    ev.dump(output / "C11_umap.json", info)
    print(pdf)
    if args.check or args.export_plot_data:
        reference = json.loads((HERE / "reference.json").read_text())
        compare(info, reference)
        validate_points(points, reference)
    if args.check:
        repro = HERE.parents[3]
        sys.path.insert(0, str(repro))
        from figure_check import check_figure
        print(check_figure(pdf, repro / "paper_figures/Figure_C11.pdf"))
    if args.export_plot_data:
        text = json.dumps(points, allow_nan=False, separators=(",", ":")) + "\n"
        ev.publish(args.export_plot_data, text.encode())
        print(args.export_plot_data)


if __name__ == "__main__":
    main()
