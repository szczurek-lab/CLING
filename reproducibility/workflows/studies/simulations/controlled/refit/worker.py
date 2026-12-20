"""Run one fit in a fresh interpreter. Never read planted scores or loadings."""
from __future__ import annotations

import gc
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from threadpoolctl import threadpool_info

import comparators
from design import VIEWS, digest, load_np, parameters, save, schedule, sha


def check_cores(cpus):
    if cpus:
        for thread in Path("/proc/self/task").iterdir():
            try:
                if not os.sched_getaffinity(int(thread.name)) <= cpus:
                    raise RuntimeError("Thread outside the allocated cores")
            except ProcessLookupError:
                pass
    n = max((x["num_threads"] for x in threadpool_info()), default=0)
    if n > 4:
        raise RuntimeError("A numerical thread pool exceeds the four-core budget")
    return n


def select(out, method):
    """Apply the 1% criterion post fit. Preserve native embeddings and flag fallbacks."""
    z, r = out["Z"], out["r2"]
    if r is None:
        if method not in ("mojitoo", "multigrate"):
            raise ValueError("Missing variance fractions for a linear method")
        raw = keep = np.ones(z.shape[1], dtype=bool)
    else:
        if r.shape != (30, 3) or not np.isfinite(r).all():
            raise ValueError("Invalid single-factor variance fractions")
        raw = r.max(axis=1) >= 0.01
        keep = raw.copy()
        if not raw.any():
            keep[int(np.argsort(-r.max(axis=1))[0])] = True
    return z[:, keep], raw, keep


def worker(block, label, data, cpus, signal_fd):
    case = schedule()[block]
    method = "cling" if label == "cling_mild" else label
    if label not in case["order"]:
        raise ValueError(f"{label} is outside the design for {block}")
    if method.startswith("cling"):
        import solver
        import sklearn.decomposition  # noqa: F401  pre-load before timing
    else:
        comparators.prepare(method)
    views = load_np(data / (block + ".npz"))
    hashes = json.loads((data / (block + ".json")).read_text())["hashes"]
    if tuple(views) != VIEWS or any(digest(v) != hashes[k] for k, v in views.items()):
        raise ValueError("Inconsistent worker input")
    packages = {}
    for package in ("numpy", "scipy", "pandas", "scikit-learn", "threadpoolctl", "torch",
                    "muvi", "mofapy2", "scvi-tools", "multigrate", "anndata", "pyro-ppl"):
        try:
            packages[package] = md.version(package)
        except md.PackageNotFoundError:
            pass
    seed = case["seed"]
    hp = parameters(case, label)
    directory = Path.cwd()
    cpus = set(map(int, cpus.split(","))) if cpus else set()
    info = dict(block=block, method=label, seed=seed, versions=packages, settings=hp,
                python=sys.version.split()[0], hashes=hashes, cpus=sorted(cpus))
    gc.collect()
    before = check_cores(cpus)
    os.write(signal_fd, b"1")
    start = time.perf_counter()
    try:
        if method.startswith("cling"):
            out = solver.run(views, seed, method, hp)
        else:
            out = comparators.run(views, seed, method, hp, directory)
        chosen, raw, keep = select(out, method)
        status = "returned"
    except comparators.NoEmbedding as exc:
        if method != "mojitoo":
            raise
        status = "no_embedding"
        info["error"] = str(exc)
    finally:
        elapsed = time.perf_counter() - start
        os.write(signal_fd, b"0")
        os.close(signal_fd)

    info.update(status=status, fit_s=elapsed, pool_max=max(before, check_cores(cpus)))
    if status == "returned":
        if (chosen.shape[0] != case["N"] or chosen.shape[1] == 0
                or (method != "mojitoo" and out["Z"].shape[1] != 30)):
            raise ValueError("Invalid embedding")
        arrays = dict(Z=out["Z"], raw=raw, keep=keep)
        if out["W"] is not None:
            arrays.update({"W_" + k: out["W"][k] for k in VIEWS})
            arrays["r2"] = out["r2"]
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ArithmeticError("Nonfinite fit")
        path = directory / "fit.npz"
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
        info.update(K_raw=int(raw.sum()), K_retained=int(keep.sum()), fallback=not raw.any(),
                    K_native=out["Z"].shape[1], fit=out["info"], fit_sha256=sha(path))
    save(directory / "worker.json", info)


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
