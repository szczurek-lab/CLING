"""One private CPU worker. Load and prepare inputs before starting the fitting clock."""

import gc
import hashlib
import importlib.metadata as md
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_info

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from studies.scnmt.controlled import paths
from studies.scnmt.controlled.paths import N, THREADS, VIEWS, require


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def check_threads(cores):
    require(sorted(os.sched_getaffinity(0)) == cores, "Worker changed CPU affinity")
    for task in Path("/proc/self/task").iterdir():
        try:
            require(os.sched_getaffinity(int(task.name)) <= set(cores), "Thread outside allocation")
        except ProcessLookupError:
            pass


def pools():
    return [
        dict(lib=p["internal_api"], version=p.get("version"), threads=p["num_threads"])
        for p in threadpool_info()
    ]


@contextmanager
def measured(info):
    """Mark the timed interval for the external process-tree RSS sampler."""
    fd = int(os.environ["MONITOR_FD"])
    gc.collect()
    check_threads(info["cpus"])
    info["pools_start"] = pools()
    info["before_hwm_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    info["start_unix"] = time.time()
    os.write(fd, b"1")
    cpu, start = time.process_time(), time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        cpu_elapsed = time.process_time() - cpu
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        os.write(fd, b"0")
    info.update(
        fit_seconds=elapsed,
        peak_self_through_fit_mib=peak,
        cpu_seconds=cpu_elapsed,
        child_cpu_seconds=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
        pools_end=pools(),
        end_unix=time.time(),
    )
    check_threads(info["cpus"])


def torch_threads():
    import torch

    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def impute(x):
    """Median imputation on standardized features for PCA, MuVI and MOJITOO."""
    if not np.isnan(x).any():
        return x
    med = np.nanmedian(x, axis=0)
    require(np.isfinite(med).all(), "Feature without observations")
    y = x.copy()
    rows, cols = np.where(np.isnan(y))
    y[rows, cols] = med[cols]
    return y


def inputs(data_dir, complete=False):
    data = {}
    samples = None
    for view in VIEWS:
        d = pd.read_csv(data_dir / f"view_{view}.tsv", sep="\t", index_col=0)
        ids = d.index.to_numpy(dtype=str)
        require(
            d.shape == (N, 500) and d.index.is_unique, "Incorrect dimensions or duplicate cells"
        )
        if samples is None:
            samples = ids
        require(np.array_equal(ids, samples), "View rows must be aligned before fitting")
        x = d.to_numpy(dtype=np.float64)
        require(not np.isinf(x).any() and np.isfinite(x).any(axis=0).all(), "Invalid input")
        data[view] = impute(x) if complete else x
    return data, samples


def select(r2):
    require(r2.shape == (30, len(VIEWS)) and np.isfinite(r2).all(), "Invalid variance matrix")
    best = r2.max(axis=1)
    kept = np.flatnonzero(best >= 0.01)
    return kept if len(kept) else np.array([best.argmax()])


def linear_arrays(data, full, weights, r2, kept, elbo=None):
    """Retain the full model so selection can be checked without refitting."""
    require(len(weights) == len(VIEWS) and np.array_equal(kept, select(r2)), "Invalid linear fit")
    arrays = dict(Z_full=full, r2=r2, kept=kept)
    scores, totals = [], []
    for view, w in zip(VIEWS, weights):
        require(w.shape == (data[view].shape[1], full.shape[1]), "Invalid loading shape")
        arrays["W_full_" + view] = w
        y = data[view] - np.nanmean(data[view], axis=0)
        total = float(np.nansum(y * y))
        require(total > 0, "Zero-variance view")
        totals.append(total)
        scores.append(
            [
                1 - np.nansum((y - full[:, ix] @ w[:, ix].T) ** 2) / total
                for ix in (np.arange(full.shape[1]), kept)
            ]
        )
    broad, selected = np.asarray(scores).T
    arrays.update(
        var_expl_per_view=selected,
        var_expl_per_view_full=broad,
        var_expl_total=np.average(selected, weights=totals),
        var_expl_total_full=np.average(broad, weights=totals),
    )
    if elbo is not None and np.isfinite(elbo):
        arrays["final_elbo"] = float(elbo)
    return arrays


def fit_cling(config, seed, data_dir, info):
    import cling
    import cling.inference.stability  # load the solver outside the clock
    from common.methods.cling import _build_hp

    args = config["hparams"]
    hp = _build_hp(args["priors"])
    h = hp.shrinkage
    require(
        (h.a1, h.b1, h.a2, h.b2) == (3, 1, 3, 1)
        and hp.precision.a_alpha == hp.precision.b_alpha == 0.1,
        "Unexpected CLING priors",
    )
    require(
        args["variant"] == "cling"
        and args["init_mode"] == "pca"
        and args["center"]
        and not args["scale_views"]
        and args["prune_threshold"] is None
        and args["convergence_mode"] == "stability"
        and args["max_iter"] == 48000,
        "Expected the controlled fixed-width CLING configuration",
    )
    data, samples = inputs(data_dir)
    views = list(data.values())
    info.update(
        input_digest={k: digest(v) for k, v in data.items()},
        prior_rate=h.b1,
        prior_shape=h.a1,
        initial_K=config["K_max"],
        ceiling=args["max_iter"],
        nobs=sum(int(np.isfinite(v).sum()) for v in views),
    )
    with measured(info):
        fitted = cling.fit(
            views,
            K_init=config["K_max"],
            variant=args["variant"],
            seed=seed,
            hp=hp,
            init_mode=args["init_mode"],
            center=args["center"],
            scale_views=args["scale_views"],
            training=cling.TrainingOptions(
                convergence_mode=args["convergence_mode"], max_iter=args["max_iter"], verbose=False
            ),
        )
        started = time.perf_counter()
        r2 = fitted.variance_explained_per_factor_view()
        kept = select(r2)
        full = fitted.get_factors().copy()
        z = full[:, kept].copy()
        selection = time.perf_counter() - started
    solver = fitted.training.stability
    require(solver is not None and solver["mode"] == "pattern", "Expected repeated-mask CLING")
    info.update(
        kept=kept.tolist(),
        K_full=full.shape[1],
        solver=solver,
        passed=fitted.training.converged,
        variance_helpers_s={"final_variance_and_selection": selection},
    )
    extras = linear_arrays(data, full, fitted.get_weights(), r2, kept, solver["final_elbo"])
    return samples, z, extras


def timed_helper(fn, key, costs):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        costs[key] = costs.get(key, 0.0) + (time.perf_counter() - start)
        return result

    return wrapper


def fit_linear(config, seed, data_dir, info):
    from common.methods import get_adapter

    method = info["method"]
    if method == "muvi":
        import muvi  # noqa: F401

        torch_threads()
    elif method == "mofa":
        import mofapy2.run.entry_point  # noqa: F401
    data, samples = inputs(data_dir, complete=method != "mofa")
    adapter = get_adapter(method)
    costs = {}
    mod = sys.modules[type(adapter).__module__]
    with ExitStack() as stack:
        # Keep variance diagnostics inside the original fitting interval.
        for key in ("explained_variance_per_view", "explained_variance_per_factor_view"):
            stack.enter_context(patch.object(mod, key, timed_helper(getattr(mod, key), key, costs)))
        random.seed(seed)
        np.random.seed(seed)
        with measured(info):
            result = adapter.fit(
                data, K_max=config["K_max"], hparams=dict(config["hparams"]), seed=seed
            )
            r2 = np.asarray(result.var_expl_per_factor_view, dtype=float)
            kept = select(r2)
            full = np.asarray(result.Z, dtype=float)
            z = full[:, kept].copy()
    require(result.success and len(costs) == 2, "Incomplete adapter fit")
    info.update(
        hparams=config["hparams"],
        kept=kept.tolist(),
        K_full=full.shape[1],
        variance_helpers_s=costs,
    )
    # Adapters may mutate input views. Reopen for the untimed reconstruction check.
    snapshot, _ = inputs(data_dir, complete=method != "mofa")
    weights = [np.array(w, dtype=float) for w in result.W]
    extra = linear_arrays(snapshot, full, weights, r2, kept, result.final_elbo)
    extra["adapter_var_view"] = result.var_expl_per_view
    return samples, z, extra


def fit_mojitoo(config, seed, data_dir, info):
    from sklearn.decomposition import PCA

    require(
        config["upstream"] == paths.UPSTREAM
        and config["bh_threshold"] == 0.05
        and config["n_pcs_per_view"] == 30,
        "Check the official R entry point",
    )
    data, samples = inputs(data_dir, complete=True)
    upstream = paths.absolute(os.environ["MOJITOO_UPSTREAM"])
    script = paths.WF / "analysis/official_mojitoo.R"
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        out = Path(tmp) / "result.tsv"
        with measured(info):
            files = []
            for view, x in data.items():
                scores = PCA(
                    n_components=config["n_pcs_per_view"], random_state=seed
                ).fit_transform(x)
                f = Path(tmp) / f"view_{view}.tsv"
                pd.DataFrame(scores, index=samples).to_csv(f, sep="\t")
                files.append(f)
            subprocess.run(
                [os.environ.get("CLING_RSCRIPT", "Rscript"), script, upstream, out, *files],
                check=True,
            )
            frame = pd.read_csv(out, sep="\t", index_col=0)
            z = frame.to_numpy(dtype=float)
        require(np.array_equal(frame.index.astype(str), samples), "R changed cell order")
    info["upstream"] = config["upstream"]
    return samples, z, {}


def fit_multigrate(config, seed, data_dir, info):
    import multigrate_full as mg

    torch_threads()
    mg.scvi.settings.seed = seed
    width = config["width"]
    require(
        md.version("multigrate") == "1.0.1" and info["method"] == f"multigrate-{width}",
        "Unexpected Multigrate release or latent dimension",
    )
    frames = mg.load_views(data_dir, "scnmt")
    samples = next(iter(frames.values())).index.to_numpy(dtype=str)
    with measured(info):
        modalities = []
        for name, frame in frames.items():
            obj = mg.anndata.AnnData(X=frame.to_numpy().copy())
            obj.obs_names = frame.index.astype(str)
            obj.var_names = [f"{name}_{feature}" for feature in frame.columns]
            modalities.append([obj])
        ad = mg.multigrate.data.organize_multimodal_anndatas(
            adatas=modalities, layers=[[None]] * len(modalities)
        )
        ad.obs["size_factors"] = 1.0
        mg.multigrate.model.MultiVAE.setup_anndata(ad, size_factor_key="size_factors")
        model = mg.multigrate.model.MultiVAE(ad, z_dim=width, losses=["mse"] * len(modalities))
        model.train(accelerator="cpu", devices=1)
        model.get_model_output(ad)
        z = np.asarray(ad.obsm["X_multigrate"]).astype(np.float32, copy=True)
    require(
        z.shape == (N, width) and np.array_equal(ad.obs_names.to_numpy(dtype=str), samples),
        "Multigrate changed cell order or embedding width",
    )
    info.update(epochs=len(model.history.get("elbo_train", [])), width=width)
    return samples, z, {}


def main(seed, name, position):
    require(paths.order(seed)[position] == name, "Unexpected method order")
    sys.path[:0] = [str(paths.REPO / "src"), str(paths.BENCH), str(paths.WF / "analysis")]
    root, data = paths.run_dir(), paths.data_dir()
    cfg = yaml.safe_load(paths.CONFIG.read_text())
    cores = sorted(os.sched_getaffinity(0))
    require(
        len(cores) == THREADS
        and len({paths.group(c)[0] for c in cores}) == 1
        and len({paths.group(c) for c in cores}) == THREADS,
        "Invalid CPU allocation",
    )
    info = dict(
        views=VIEWS,
        setting="scnmt",
        seed=seed,
        method=name,
        node=platform.node(),
        cpus=cores,
        pid=os.getpid(),
        socket=paths.group(cores[0])[0],
        position=position,
        python=sys.version.split()[0],
        job=os.getenv("SLURM_JOB_ID", os.environ.get("SCNMT_BLOCK_ID")),
    )
    if name in cfg["methods"]:
        spec = cfg["methods"][name]
        require(
            spec["K_max"] == 30
            and spec["selection"] == "posthoc_r2"
            and cfg["posthoc_prune_threshold"] == 0.01,
            "Invalid selection configuration",
        )
        worker = fit_cling if name == "cling" else fit_linear
    else:
        spec = cfg["native_embeddings"][name]
        worker = fit_mojitoo if name == "mojitoo-official" else fit_multigrate
    ids, z, extras = worker(spec, seed, data, info)
    ids = np.asarray(ids, dtype=str)
    ref = (
        pd.read_csv(data / f"view_{VIEWS[0]}.tsv", sep="\t", usecols=[0])
        .iloc[:, 0]
        .to_numpy(dtype=str)
    )
    require(
        len(set(ids)) == N
        and np.array_equal(ids, ref)
        and z.ndim == 2
        and z.shape[0] == N
        and 0 < z.shape[1] <= 30
        and np.isfinite(z).all(),
        "Invalid embedding",
    )
    require(all(np.isfinite(v).all() for v in extras.values()), "Non-finite diagnostic")
    info["software"] = {}
    for pkg in (
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "muvi",
        "mofapy2",
        "torch",
        "multigrate",
        "scvi-tools",
        "pyro-ppl",
        "anndata",
        "threadpoolctl",
    ):
        try:
            info["software"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    dest = root / "private" / str(seed) / f"{name}.npz"
    with dest.open("xb") as f:
        np.savez(f, samples=ids, Z=z, **extras)
    info.update(
        K=z.shape[1],
        N=N,
        z_digest=digest(z),
        embedding_sha=paths.sha(dest),
        embedding=str(dest.relative_to(root)),
    )
    paths.save(root / "runs" / str(seed) / f"{name}.json", info)
    require(
        info.get("passed", True), "CLING reached the safety limit without satisfying the criterion"
    )
    print("COMPLETE", name, seed, info["K"], info["fit_seconds"])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
