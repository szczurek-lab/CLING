"""Train the locked 16-candidate GBM grid and evaluate the frozen projections."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from studies.gbm.controlled import paths, projected
from studies.gbm.controlled.paths import require

sys.path[:0] = [str(paths.REPO / "src"), str(paths.WF / "analysis")]
import gbm_independent as protocol


def outcomes(work, out, annotation):
    """Lock the ranks and prior before reading molecular test annotations."""
    from gbm_outcomes import molecular, scaled_scores, select

    choices, grid = select(work, protocol.METHODS)
    require(len(grid) == 16 and len(choices) == 6, "Incomplete validation grid")
    for record in grid:
        if record["method"] == "cling":
            require(record["converged"], "Unresolved CLING training candidate")
    out.mkdir(exist_ok=False)
    paths.save(out / "selected-ranks.json", choices)
    pd.DataFrame(grid).to_csv(out / "validation-grid.csv", index=False)
    ids = json.loads((work / "splits.json").read_text())
    labels = pd.read_csv(annotation, sep="\t", comment="#", dtype=str).set_index("SAMPLE_ID")
    rows = []
    for method, rank in choices.items():
        scores, keep, _, _ = scaled_scores(work, method, rank)
        rows += molecular(scores, labels, ids, method, keep)
    require(len(rows) == 120, "Unexpected number of molecular endpoints")
    pd.DataFrame(rows).to_csv(out / "molecular-performance.csv", index=False)
    print("Validated ranks and outcomes", choices)


def fit(work, method, rank, prior):
    require(
        method in protocol.METHODS and rank in protocol.RANKS and prior in projected.PRIOR,
        "Unexpected training configuration",
    )
    if method in ("muvi", "sofa"):
        import torch

        torch.set_num_threads(paths.THREADS)
        torch.set_num_interop_threads(1)
    stem = f"{method}-{rank}" + ("" if prior == "primary" else "-" + prior)
    require(
        not any((work / (stem + suffix)).exists() for suffix in (".npz", ".json", "-unpruned.npz")),
        "An output for this training configuration already exists",
    )
    protocol.fit(
        SimpleNamespace(
            method=method,
            rank=rank,
            prior=prior,
            work=work,
            output=work,
            benchmarks=paths.BENCH,
            save_unpruned=method == "cling" and prior == "primary",
        )
    )


def main(args):
    os.umask(0o077)
    require(protocol.SEED == 1701 and protocol.RANKS == (15, 30), "Unexpected validation split")
    root = paths.experiment()
    work = root / "validation/work"
    base = paths.raw_dir()
    annotation = base / "gbm_tcga_pub2013/data_clinical_sample.txt"
    if args == ["prepare"]:
        from gbm_download import SHA256, verify

        for name, digest in SHA256.items():
            verify(base / name, digest)
        protocol.prepare(SimpleNamespace(work=work, raw=base / "gbm_tcga", brennan=annotation))
        projected.collect(work)
    elif args == ["outcomes"]:
        outcomes(work, work.parent / "outcomes", annotation)
    elif args == ["thresholds"]:
        projected.evaluate(root, annotation)
    else:
        require(len(args) == 3, "Pass prepare, METHOD RANK PRIOR, outcomes or thresholds")
        fit(work, args[0], int(args[1]), args[2])


if __name__ == "__main__":
    main(sys.argv[1:])
