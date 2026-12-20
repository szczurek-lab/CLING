"""Prepare the three biological datasets for the Multigrate workers."""

import anndata
import multigrate
import numpy as np
import pandas as pd
import scvi
import torch


def load_views(directory, dataset):
    if dataset == "pbmc":
        qc = pd.read_csv(directory / "feature_qc_selected.tsv.gz", sep="\t")
        result = {}
        for name in ("rna", "atac"):
            with np.load(directory / f"view_{name}.npz", allow_pickle=False) as source:
                cells = source["samples"].astype(str)
                features = source["features"].astype(str)
                z = source["X"].astype(np.float32)
            info = qc.loc[qc["view"] == name].set_index("feature_label").loc[features]
            if (info.detected_cells >= len(cells)).any():
                raise ValueError("Cannot invert normalization without an observed zero for every feature")
            sd = np.sqrt(info.normalized_variance.to_numpy() * len(cells) / (len(cells) - 1))
            values = (z - z.min(axis=0)) * sd
            result[name] = pd.DataFrame(values.astype(np.float32), index=cells, columns=features)
    else:
        result = {}
        names = ("rna", "motif_met", "motif_acc") if dataset == "scnmt" else ("brain", "cerebellum", "heart", "liver", "testis")
        for name in names:
            frame = pd.read_csv(directory / f"view_{name}.tsv", sep="\t", index_col=0)
            observed = frame.notna().any(axis=1)
            # The package detects missing modalities by a zero row sum. Translate
            # signed standardized measurements to positive support without changing
            # within-view differences. Reserve all-zero rows for absent modalities.
            frame = frame.fillna(frame.median()) - frame.min() + 1e-5
            frame.loc[~observed] = 0.0
            result[name] = frame.astype(np.float32)
    first = next(iter(result.values())).index
    if first.has_duplicates or any(not first.equals(frame.index) for frame in result.values()):
        raise ValueError("Views require identical, unique cell IDs in the same row order")
    return result
