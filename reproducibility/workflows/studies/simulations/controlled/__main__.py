"""Render a separate results directory without modifying the manuscript inputs."""

import argparse
from pathlib import Path

from . import figures, statistics_sim, summary


def build(data_dir, destination):
    destination.mkdir(parents=True, exist_ok=True)
    attempts = data_dir / "attempts.csv"
    summary.summarize(attempts, destination)
    computed = statistics_sim.generate(destination, attempts)
    figures.render(destination, comparisons=statistics_sim.figure_comparisons(computed), data_dir=data_dir)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="directory with attempts.csv and retention.csv")
    cli.add_argument("--output", type=Path, required=True, help="new directory for figures and tables")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose an unused output path")
    build(args.input, args.output)
