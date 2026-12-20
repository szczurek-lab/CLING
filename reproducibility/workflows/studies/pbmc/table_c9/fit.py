"""One new native fit, no scoring in this process. No prior fit supplies any coordinates."""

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
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).absolute().parent))
from paths import BENCH, DATA, ROOT, UP, WF, group, save, setup, sha
from summarize import METHODS

setup()

clock = time.perf_counter


def mark(start):
    os.write(int(os.environ["MONITOR_FD"]), b"1" if start else b"0")


def hwm():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def stats():
    return [
        dict(lib=p["internal_api"], version=p.get("version"), threads=p["num_threads"])
        for p in threadpool_info()
    ]


def check_threads():
    assert sorted(os.sched_getaffinity(0)) == cores
    for p in Path("/proc/self/task").iterdir():
        try:
            assert os.sched_getaffinity(int(p.name)) <= set(cores)
        except ProcessLookupError:
            pass


def start():
    gc.collect()
    check_threads()
    info["pools_start"] = stats()
    info["before_hwm_mib"] = hwm()
    info["start_unix"] = time.time()
    mark(True)
    return time.process_time(), clock()


def stop(t):
    elapsed = clock() - t[1]
    core_time = time.process_time() - t[0]
    peak = hwm()
    mark(False)
    info.update(
        fit_seconds=elapsed,
        peak_self_through_fit_mib=peak,
        cpu_seconds=core_time,
        child_cpu_seconds=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
        pools_end=stats(),
        end_unix=time.time(),
    )
    check_threads()


def torch_threads():
    import torch

    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    info["torch_threads"] = torch.get_num_threads()


def record_extra(cost):
    info["variance_helpers_s"] = cost
    info["before_variance_s"] = info["fit_seconds"] - sum(cost.values())


def run_linear():
    import yaml
    from common.methods import get_adapter
    from real_pbmc_multiome.views import keep_mask, load_views

    if name == "muvi":
        import muvi  # noqa: F401  pre-import outside timer

        torch_threads()
    elif name == "mofa":
        import mofapy2.run.entry_point  # noqa: F401  pre-import outside timer
    cfg = yaml.safe_load((BENCH / "real_pbmc_multiome/configs/methods.yaml").read_text())
    opts = cfg["methods"][name]
    assert (
        opts["K_max"] == 30
        and opts["selection"] == "posthoc_r2"
        and cfg["posthoc_prune_threshold"] == 0.01
    )
    data, samples, *_ = load_views(DATA, ["atac", "rna"])
    adapter = get_adapter(name)
    costs = {}

    def timed(func, label):
        def calc(*args, **kwargs):
            t = clock()
            val = func(*args, **kwargs)
            costs[label] = costs.get(label, 0.0) + clock() - t
            return val

        return calc

    mod = sys.modules[type(adapter).__module__]
    for k in ("explained_variance_per_view", "explained_variance_per_factor_view"):
        setattr(mod, k, timed(getattr(mod, k), k))
    random.seed(seed)
    np.random.seed(seed)
    t = start()
    result = adapter.fit(data, K_max=30, hparams=dict(opts["hparams"]), seed=seed)
    r2 = np.asarray(result.var_expl_per_factor_view, dtype=float)
    kept = np.where(keep_mask(r2, 0.01, 1))[0]
    full = np.asarray(result.Z, dtype=float)
    z = full[:, kept].copy()
    stop(t)
    record_extra(costs)
    assert result.success and r2.shape == (full.shape[1], 2) and len(costs) == 2
    info.update(hparams=opts["hparams"], kept=kept.tolist(), K_full=full.shape[1])
    return (
        samples,
        z,
        dict(
            Z_full=full,
            W_full_atac=np.array(result.W[0]),
            W_full_rna=np.array(result.W[1]),
            r2=r2,
            kept=kept,
        ),
    )


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def run_cling():
    from real_pbmc_multiome.views import keep_mask, load_views
    from solver import fit_pbmc

    data, samples, *_ = load_views(DATA, ["atac", "rna"])
    assert all(x.shape == (12012, 2000) for x in data.values())
    info.update(
        input_digest={k: digest(x) for k, x in data.items()},
        prior_rate=1.0,
        prior_shape=3.0,
        initial_K=30,
        ceiling=48000,
    )
    t = start()
    model, solver = fit_pbmc(data, seed, cap=48000, k=30)
    t2 = clock()
    r2 = model.variance_explained_per_factor_view()
    kept = np.where(keep_mask(r2, 0.01, 1))[0]
    full = model.get_factors().copy()
    z = full[:, kept].copy()
    sel = clock() - t2
    stop(t)
    record_extra(dict(final_variance_and_selection=sel))
    wa, wr = [np.array(w, dtype=float, copy=True) for w in model.get_weights()]
    info.update(
        kept=kept.tolist(),
        K_full=full.shape[1],
        solver=solver,
        passed=solver["reason"] != "cap",
        wr_digest=digest(wr[:, kept]),
    )
    return (
        samples,
        z,
        dict(
            Z_full=full, W_full_rna=wr, W_full_atac=wa, r2=r2, kept=kept, final_elbo=solver["final_elbo"]
        ),
    )


def run_multi():
    import multigrate_full as mg

    torch_threads()
    mg.scvi.settings.seed = seed
    assert md.version("multigrate") == "1.0.1"
    width = int(name.split("-")[-1])
    frames = mg.load_views(DATA, "pbmc")
    samples = next(iter(frames.values())).index.to_numpy(dtype=str)
    t = start()
    modalities = []
    for nm, frame in frames.items():
        obj = mg.anndata.AnnData(X=frame.to_numpy().copy())
        obj.obs_names = frame.index.astype(str)
        obj.var_names = [f"{nm}_{f}" for f in frame.columns]
        modalities.append([obj])
    ad = mg.multigrate.data.organize_multimodal_anndatas(
        adatas=modalities, layers=[[None]] * len(modalities)
    )
    ad.obs["size_factors"] = 1.0
    mg.multigrate.model.MultiVAE.setup_anndata(ad, size_factor_key="size_factors")
    org = clock() - t[1]
    model = mg.multigrate.model.MultiVAE(ad, z_dim=width, losses=["mse"] * len(modalities))
    model.train(accelerator="cpu", devices=1)
    model.get_model_output(ad)
    z = np.asarray(ad.obsm["X_multigrate"]).astype(np.float32, copy=True)
    stop(t)
    assert z.shape == (12012, width) and np.array_equal(ad.obs_names.to_numpy(dtype=str), samples)
    info.update(epochs=len(model.history.get("elbo_train", [])), width=width, organize_s=org)
    return samples, z, {}


def run_mojitoo():
    import pandas as pd
    from run_mojitoo import read_view
    from sklearn.decomposition import PCA

    views = []
    samples = None
    for k in ["atac", "rna"]:
        ids, v = read_view(DATA / f"view_{k}.npz")
        if samples is not None:
            assert np.array_equal(ids, samples)
        else:
            samples = ids
        assert np.isfinite(v).all()
        views.append(v)
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        tmp = Path(tmp)
        out = tmp / "result.tsv"
        t = start()
        paths = []
        for k, x in zip(["atac", "rna"], views):
            y = PCA(n_components=30, random_state=seed).fit_transform(x)
            f = tmp / f"view_{k}.tsv"
            pd.DataFrame(y, index=samples).to_csv(f, sep="\t")
            paths.append(str(f))
        pca_elapsed = clock() - t[1]
        subprocess.run(
            [
                os.environ.get("CLING_RSCRIPT", "Rscript"),
                str(WF / "analysis/official_mojitoo.R"),
                str(UP),
                str(out),
                *paths,
            ],
            check=True,
        )
        a = pd.read_csv(out, sep="\t", index_col=0)
        z = a.to_numpy(dtype=float)
        stop(t)
        assert np.array_equal(a.index.astype(str), samples)
    info.update(pca_and_write_s=pca_elapsed, upstream="1ee6af174fc8ba31641f82baaec589ec6ebb4576")
    return samples, z, {}


if __name__ == "__main__":
    seed = int(sys.argv[1])
    name = sys.argv[2]
    position = int(sys.argv[3])
    assert 0 <= seed <= 24 and name in METHODS
    pid = os.getpid()
    cores = sorted(os.sched_getaffinity(0))
    assert (
        len(cores) == 4
        and len({group(c)[0] for c in cores}) == 1
        and len({group(c) for c in cores}) == 4
    )
    info = dict(
        seed=seed,
        method=name,
        node=platform.node(),
        cpus=cores,
        pid=pid,
        socket=group(cores[0])[0],
        position=position,
        python=sys.version.split()[0],
        job=os.environ["SLURM_JOB_ID"],
    )
    runner = (
        run_cling
        if name == "cling"
        else run_mojitoo
        if name == "mojitoo-official"
        else run_multi
        if name.startswith("multigrate-")
        else run_linear
    )
    ids, z, extras = runner()
    ids = np.asarray(ids, dtype=str)
    assert (
        len(ids) == len(set(ids)) == 12012 == z.shape[0]
        and z.ndim == 2
        and z.shape[1] > 0
        and np.isfinite(z).all()
    )
    with np.load(DATA / "view_atac.npz", allow_pickle=False) as f:
        assert np.array_equal(ids, f["samples"].astype(str))
    assert all(np.isfinite(v).all() for v in extras.values())
    info["software"] = {}
    for pkg in [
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
    ]:
        try:
            info["software"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    info.update(K=z.shape[1], N=len(ids), z_digest=digest(z))
    dest = ROOT / "private" / str(seed) / (name + ".npz")
    with dest.open("xb") as f:
        np.savez(f, samples=ids, Z=z, **extras)
    info.update(embedding_sha=sha(dest), embedding=str(dest.relative_to(ROOT)))
    save(ROOT / "runs" / str(seed) / (name + ".json"), info)
    if not info.get("passed", True):
        raise RuntimeError(
            "CLING exhausted the iteration budget without satisfying the convergence checks"
        )
    print("COMPLETE", name, seed, info["K"], info["fit_seconds"], flush=True)
