"""Replay the checkpoint decision at every recorded sweep across 25 seeds."""

import csv
from itertools import groupby
from pathlib import Path

from cling.inference.monitor import Monitor


def test_replay_stops():
    here = Path(__file__).parent
    with (here.parent / "enrichment/results/fit_checks.csv").open(newline="") as stream:
        fits = {int(row["seed"]): row for row in csv.DictReader(stream)}
    with (here / "checkpoints.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1600
    stops = []
    for seed, records in groupby(rows, lambda row: int(row["seed"])):
        monitor = Monitor(12012 * 4000)
        previous = None
        for record in records:
            assert monitor.quick is None
            elbo = float(record["elbo"])
            sweep = int(record["sweep"])
            mask = record["retained_indices"]
            assert len(mask.split()) == 12
            movement = [
                float(record[key]) if record[key] else None
                for key in ("min_z_cos", "min_w_cos", "full_drift", "retained_drift")
            ]
            passed = monitor.add(
                sweep, elbo, record["valid"] == "True", mask == previous, *movement
            )
            assert record["block_passed"] == ("" if passed is None else str(passed))
            previous = mask
        fit = fits[seed]
        assert monitor.quick == int(fit["stop"]) == sweep
        assert monitor.standard is None and fit["reason"] == "early_exit"
        assert elbo == float(fit["final_elbo"])
        stops.append(seed)
    assert stops == list(range(25))
