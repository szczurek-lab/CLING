"""Draw the Evo-Devo panels from the checked-in figure inputs.

python plot_from_tables.py OUTPUT_DIR [--figure 7|8|9|10]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from factor_concentration import FILES, METHODS, ORGANS, SPECIES, read_table, validate

HERE = Path(__file__).resolve().parent
SPECIES_COLORS = dict(zip(SPECIES, plt.get_cmap("tab10").colors))


def save(fig, dest):
    fig.savefig(dest, dpi=215, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def shared_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "axes.labelcolor": "#232323", "xtick.color": "#353535", "ytick.color": "#353535",
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.titleweight": "bold",
    })


def plot_concentration(records, dest):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.85))
    fig.subplots_adjust(left=.18, right=.985, bottom=.19, top=.86, wspace=.16)
    labels = [v[0] for v in METHODS.values()]
    positions = np.arange(len(labels))
    colors = [v[1] for v in METHODS.values()]
    for ax, metric, name, xlabel in zip(
            axes, ["stage_rho", "species_eta2"], ["a   Developmental stage", "b   Species"],
            ["Maximum absolute Spearman correlation", "Maximum species η²"]):
        summary = records.groupby("method")[metric].agg(["mean", "std"]).loc[list(METHODS)]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e2e2", linewidth=.65)
        ax.barh(positions, summary["mean"], height=.55, color=colors,
                xerr=summary["std"], error_kw={"ecolor": "#272727", "capsize": 2.1, "elinewidth": .8, "capthick": .8})
        for y, value in zip(positions, summary["mean"]):
            ax.text(1.20, y, f"{value:.3f}", ha="right", va="center", fontsize=8)
        ax.set_yticks(positions, labels=labels, fontsize=8.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlim(0, 1.23)
        ax.set_ylim(len(labels)-.45, -.55)
        ax.set_xlabel(xlabel, fontsize=8.1)
        ax.set_title(name, loc="left", fontsize=10)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 1)
    save(fig, dest)


def plot_trajectories(records, dest):
    fig, axes = plt.subplots(4, 2, figsize=(7.10, 7.15))
    fig.subplots_adjust(left=.095, right=.983, bottom=.065, top=.958, wspace=.20, hspace=.51)
    for index, (method, ax) in enumerate(zip(METHODS, axes.flat)):
        data = records[records.method == method]
        for species in SPECIES:
            group = data[data.species == species].sort_values("stage_index")
            ax.plot(group.stage_index, group.oriented_score, "-o", ms=2.3, linewidth=.95,
                    color=SPECIES_COLORS[species], label=species)
        row = data.iloc[0]
        ax.axhline(0, color="#cbcbcb", linewidth=.6, zorder=-1)
        ax.set_title(f"{chr(97+index)}   {METHODS[method][0]}", loc="left", fontsize=9.6)
        ax.text(1, 1.055, f"Factor {row.factor}, seed {row.seed}", ha="right",
                transform=ax.transAxes, fontsize=7.6, color="#444444")
        ax.set_xticks([1, 5, 10, 15, 20, 23])
        ax.set_xlim(.4, 23.6)
        ax.tick_params(labelsize=8, pad=2)
        ax.locator_params(axis="y", nbins=4)
    legend = axes.flat[-1]
    legend.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc="center", ncol=2, title="Species",
                  fontsize=8.8, title_fontsize=9.3, labelspacing=.65, handlelength=2.2, columnspacing=1.5)
    fig.supylabel("Stage-associated factor score", fontsize=9, x=.008)
    fig.supxlabel("Developmental stage index within species", fontsize=9.2, y=.012)
    save(fig, dest)


def plot_associations(data, dest):
    # Stage has a direction. The ANOVA effect for species is unsigned.
    stage = np.sign(data.age_rho) * -np.log10(np.maximum(data.age_q, 1e-300))
    species = -np.log10(np.maximum(data.species_q, 1e-300))
    matrix = np.vstack([stage, species])
    vmax = float(np.max(np.abs(matrix)))
    # Use the same print width as C.7 and C.8 to keep all 26 labels readable.
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks([0, 1], labels=["Stage (signed)", "Species"])
    ax.set_xticks(range(len(data)), labels=[f"F{i}" for i in data.factor], rotation=90, fontsize=8)
    for i, field in enumerate(["age_q", "species_q"]):
        for j, q in enumerate(data[field]):
            if q < .05:
                ax.text(j, i, "*", ha="center", va="center", fontsize=12,
                        color="white" if abs(matrix[i, j]) > .55 * vmax else "black")
    fig.colorbar(im, ax=ax, label=r"Signed or unsigned $-\log_{10}(q)$")
    ax.set_title(f"CLING factor associations, seed {data.seed.iloc[0]}")
    fig.tight_layout()
    save(fig, dest)


def plot_organ_variance(data, dest):
    matrix = data[ORGANS].to_numpy()
    fig, ax = plt.subplots(figsize=(1.2 * len(ORGANS) + 3, .34 * len(data) + 1.6))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0)
    ax.set_xticks(range(len(ORGANS)), labels=[s.capitalize() for s in ORGANS], rotation=45, ha="right")
    ax.set_yticks(range(len(data)), labels=[f"F{i}" for i in data.factor])
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if value < .5 * matrix.max() else "black")
    ax.set_title(f"CLING factor–organ variance, seed {data.seed.iloc[0]}")
    fig.colorbar(im, ax=ax, label=r"Variance explained ($R^2$)")
    fig.tight_layout()
    save(fig, dest)


def draw(output, scores, curves, factors, figure=None):
    output.mkdir(parents=True, exist_ok=True)
    shared_style()
    panels = {
        7: (plot_concentration, scores, "age_species_concentration.pdf"),
        8: (plot_trajectories, curves, "developmental_clock_by_method.pdf"),
        9: (plot_associations, factors, "factor_covariate_association.pdf"),
        10: (plot_organ_variance, factors, "factor_organ_variance.pdf"),
    }
    for number, (plot, data, name) in panels.items():
        if figure is None or figure == number:
            plot(data, output / name)
            print(f"Wrote Figure C.{number} to {output / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("out/figures"))
    parser.add_argument("--figure", type=int, choices=[7, 8, 9, 10])
    args = parser.parse_args()
    tables = [read_table(HERE / name) for name in FILES]
    reference = read_table(HERE.parent / "benchmark_scores" / "within-species.csv")
    validate(*tables, reference=reference.set_index("method", verify_integrity=True))
    draw(args.output, *tables, figure=args.figure)


if __name__ == "__main__":
    main()
