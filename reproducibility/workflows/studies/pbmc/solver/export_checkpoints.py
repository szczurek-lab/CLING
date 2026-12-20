"""Export only aggregate stopping diagnostics from the controlled PBMC records."""

import argparse
import csv
import json
from pathlib import Path


def checkpoint_rows(runs):
    for seed in range(25):
        fit = json.loads((runs / str(seed) / "cling.json").read_text())
        trial = fit["solver"]
        if (
            fit["seed"] != seed
            or fit["N"] != 12012
            or fit["initial_K"] != 30
            or len(trial["trace"]) != len(trial["log"])
            or len(trial["log"]) * 250 != trial["n_iterations"]
        ):
            raise ValueError(f"Unexpected PBMC record at seed {seed}")
        for (t, elbo, passed), step in zip(trial["log"], trial["trace"]):
            mask = [i for i, r in enumerate(step["r"]) if r >= 0.01]
            if t != step["t"] or mask != step["kept"]:
                raise ValueError(f"Inconsistent checkpoint at seed {seed}, sweep {t}")
            d = step["d"] or {}
            yield dict(
                seed=seed,
                sweep=t,
                elbo=elbo,
                retained_indices=" ".join(map(str, mask)),
                valid=d.get("valid"),
                min_z_cos=d.get("Z_min"),
                min_w_cos=d.get("W_min"),
                full_drift=d.get("full_drift"),
                retained_drift=d.get("retained_drift"),
                block_passed=passed,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", type=Path, help="PBMC runs directory containing SEED/cling.json records"
    )
    parser.add_argument("output", type=Path, help="New CSV path")
    args = parser.parse_args()
    rows = list(checkpoint_rows(args.runs))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
