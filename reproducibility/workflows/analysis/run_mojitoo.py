"""Read the aligned input matrices for the R MOJITOO workflow."""

import numpy as np
import pandas as pd


def read_view(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as source:
            return source["samples"].astype(str), source["X"].astype(float)
    frame = pd.read_csv(path, sep="\t", index_col=0)
    return frame.index.astype(str).to_numpy(), frame.to_numpy(dtype=float)
