"""Frozen simulation cases. Only the observations are passed to each worker."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "benchmarks"))
VIEWS = ("M0", "M1", "M2")
BASIC = {"cling", "mofa", "pca", "muvi", "multigrate", "mojitoo"}
ABLATIONS = {"cling_ard", "cling_mgp"}
MODELS = json.loads((HERE / "models.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(values):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def load_np(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, default=lambda x: x.tolist())


def role(family, method):
    if method == "cling_mild":
        return "prior sensitivity"
    if family == "Robustness" and method in ABLATIONS:
        return "additional ablation"
    return "primary"


def parameters(case, method):
    key = method
    if method == "cling_mild":
        key = "cling"
    elif method == "cling" and case["N"] > 1000:
        key = "cling_large"
    elif method == "multigrate" and case["family"] == "MOFA generator":
        key = "multigrate_generator"
    return MODELS[key]


def schedule():
    """Read all 992 production and eight distinct pilot blocks in the original order."""
    conditions = json.loads((HERE / "conditions.json").read_text())
    cases = {}
    observed = set()
    with (HERE / "schedule.csv").open(newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            j, seed = divmod(i, 25)
            key = f"B{j+1:02d}"
            block = row["block"]
            c = conditions[key]
            kw = c["kwargs"]
            order = row["order"].split()
            hashes = {k: row[k] for k in (*VIEWS, "Z")}
            views = tuple(hashes[k] for k in VIEWS)
            roster = BASIC if c["family"] == "Scaling" else BASIC | ABLATIONS
            if kw["N"] > 1000:
                roster = roster | {"cling_mild"}
            if (block != f"{key}-{seed:02d}" or len(order) != len(roster)
                    or set(order) != roster or views in observed
                    or any(not re.fullmatch("[a-f0-9]{64}", v) for v in (*hashes.values(), row["fingerprint"]))):
                raise ValueError(f"Invalid order, ID, or input hashes for {block}")
            observed.add(views)
            cases[block] = dict(block=block, condition=key, seed=seed, order=order,
                                N=kw["N"], true_K=kw["K"], value=float(kw[c["parameter"]]),
                                hashes=hashes, fingerprint=row["fingerprint"], **c)
    if len(cases) != 1000 or sum(len(c["order"]) for c in cases.values()) != 7850:
        raise ValueError("Incomplete simulation design")
    return cases


def fingerprint(arrays):
    """Check all values across BLAS implementations. Float inputs are never modified."""
    import numpy as np
    h = hashlib.sha256()
    for key in sorted(arrays):
        arr = arrays[key]
        h.update(key.encode())
        if arr.dtype.kind == "b":
            h.update(np.ascontiguousarray(arr).tobytes())
        else:
            h.update(np.floor(arr * 1e6 + .5).astype("<i8").tobytes())
    return h.hexdigest()


def generate(case):
    """Regenerate the original matrices and planted support independently of the models."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from common import simulators

    fn = getattr(simulators, "simulate_" + case["simulator"])
    with threadpool_limits(limits=2, user_api="blas"):
        sim = fn(**case["kwargs"], seed=case["seed"])
    views = dict(sorted(sim.data.items()))
    if tuple(views) != VIEWS or sim.Z.shape != (case["N"], case["true_K"]):
        raise ValueError("Unexpected view names or factor dimensions")
    truth = {"Z": sim.Z, "sparsity": np.array(sim.config["sparsity"], dtype=float)}
    for i, key in enumerate(VIEWS):
        x, w, mask = views[key], sim.W[i], sim.support_masks[i]
        if (x.shape != (case["N"], case["kwargs"]["D"][i])
                or w.shape != (x.shape[1], case["true_K"]) or mask.dtype.kind != "b"
                or not np.isfinite(x).all() or not np.isfinite(w).all()):
            raise ValueError(f"Invalid observations or loadings in {key}")
        support = w != 0
        if hasattr(sim, "active"):
            support &= sim.active[i][None, :]
        if not np.array_equal(mask, support):
            raise ValueError(f"Incorrect planted support mask in {key}")
        truth["W_" + key] = w
        truth["support_" + key] = mask
    hashes = {k: digest(v) for k, v in dict(views, Z=sim.Z).items()}
    if fingerprint({**views, **truth}) != case["fingerprint"]:
        raise ValueError(f"Data or truth differ from the controlled experiment for {case['block']}")
    return views, truth, hashes
