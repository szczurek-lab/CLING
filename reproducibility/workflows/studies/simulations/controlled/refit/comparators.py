"""Fresh CPU fits for the controlled simulation benchmark.

Call prepare(method) outside the fitting timer. Each fresh process calls
run() once. The caller applies the post-fit mask and measures the time.
Use full matrices here so all later scoring can use the very same fit.
"""
from __future__ import annotations

import os
import random
import subprocess
import tempfile
import types
from pathlib import Path

import numpy as np


WIDTH = 30
UPSTREAM = "1ee6af174fc8ba31641f82baaec589ec6ebb4576"


class NoEmbedding(RuntimeError):
    """The official method had too few significant axes to return an embedding."""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(method):
    """Eagerly import optional packages outside the measured interval."""
    if method in ("pca", "mojitoo"):
        from sklearn.decomposition import PCA  # noqa: F401
        if method == "mojitoo":
            import pandas  # noqa: F401
            _check(Path(os.environ["MOJITOO_UPSTREAM"]).is_dir(), "Missing upstream R checkout")
    elif method == "mofa":
        from mofapy2.run.entry_point import entry_point  # noqa: F401
    elif method in ("muvi", "multigrate"):
        if method == "muvi":
            import muvi  # noqa: F401
        else:
            import anndata  # noqa: F401
            import multigrate  # noqa: F401
            import scvi  # noqa: F401
            from common.methods.multigrate import _make_masked_inference_input, _mask_fractions  # noqa: F401
        import torch
        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        _check(torch.get_num_threads() == 4 and torch.get_num_interop_threads() == 1,
               "Unexpected Torch thread settings")
    else:
        raise ValueError(f"Unknown comparator {method}")


def _info(engine, settings, reason, iterations=None, converged=None, final_elbo=None, **extra):
    return dict(engine=engine, settings=settings, reason=reason,
                iterations=iterations, n_iterations=iterations,
                converged=converged, final_elbo=final_elbo, **extra)


def _center(data):
    return {k: x - x.mean(axis=0) for k, x in data.items()}


def _linear(y, z, w, info):
    """Rank-one 1 - SSE/SST for every factor and view, using finite dense inputs."""
    z = np.asarray(z, dtype=np.float64)
    _check(z.shape == (next(iter(y.values())).shape[0], WIDTH), "Invalid linear score shape")
    r2 = np.empty((WIDTH, len(y)), dtype=np.float64)
    zz = np.einsum("ni,ni->i", z, z)
    for i, (name, x) in enumerate(y.items()):
        wm = np.asarray(w[name], dtype=np.float64)
        _check(wm.shape == (x.shape[1], WIDTH), "Invalid loading shape")
        w[name] = wm
        total = np.einsum("ij,ij->", x, x)
        _check(np.isfinite(total) and total > 0, "Invalid centered view")
        cross = np.einsum("ij,ij->i", z.T @ x, wm.T)
        r2[:, i] = (2 * cross - zz * np.einsum("di,di->i", wm, wm)) / total
    _check(np.isfinite(r2).all(), "Nonfinite linear R2")
    return dict(Z=z, W=w, r2=r2, info=info)


def _pca(views, seed, hp):
    from sklearn.decomposition import PCA
    _check(hp.get("prune_threshold") is None and not hp.get("scale_views", False),
           "PCA requires centered full-width data")
    y = _center(views)
    model = PCA(n_components=WIDTH, random_state=seed)
    z = model.fit_transform(np.concatenate(list(y.values()), axis=1))
    cuts = np.cumsum([v.shape[1] for v in y.values()])[:-1]
    w = dict(zip(y, np.split(model.components_.T, cuts, axis=0)))
    return _linear(y, z, w, _info("sklearn.PCA", hp, "decomposition",
                                   svd_solver=getattr(model, "_fit_svd_solver", "auto")))


def _mofa(views, seed, hp):
    from mofapy2.run.entry_point import entry_point
    _check(hp.get("convergence_mode") == "slow" and hp.get("iter") == 4000
           and hp.get("dropR2") is None and not hp.get("scale_views", False),
           "Unexpected MOFA stopping, pruning or scaling")
    y = _center(views)
    ent = entry_point()
    ent.set_data_options(scale_views=False)
    ent.set_data_matrix([[x] for x in y.values()], views_names=list(y),
                        samples_names=None, features_names=None)
    ent.set_model_options(factors=WIDTH, **{k: hp[k] for k in (
        "spikeslab_weights", "ard_weights", "ard_factors", "spikeslab_factors")})
    ent.set_train_options(seed=seed, quiet=True, **{k: hp[k] for k in (
        "startDrop", "freqDrop", "iter", "convergence_mode") if k in hp})
    ent.build()

    # BayesNet can omit the terminal ELBO when slicing its training history.
    # Record the initial value and one evaluation per actual update directly
    # without any extra objective evaluation or adjustment to its decisions.
    model = ent.model
    calc, decide = model.calculateELBO, model.assess_convergence
    _check(ent.train_opts["start_elbo"] == ent.train_opts["freqELBO"] == 1,
           "Unexpected MOFA objective schedule")
    evidence = dict(count=0, converged=False, last=None)

    def objective(*args, **kwargs):
        elbo = calc(*args, **kwargs)
        evidence["count"] += 1
        evidence["last"] = float(elbo["total"])
        return elbo

    def decision(*args, **kwargs):
        result = decide(*args, **kwargs)
        evidence["converged"] = bool(result[1])
        return result

    model.calculateELBO, model.assess_convergence = objective, decision
    try:
        ent.run()
    finally:
        model.calculateELBO, model.assess_convergence = calc, decide
    n = evidence["count"] - 1
    passed = evidence["converged"]
    _check(model.trained and 0 < n <= hp["iter"] and np.isfinite(evidence["last"]),
           "Incomplete MOFA training")
    _check(passed or n >= hp["iter"] - 1, "MOFA ended without convergence or budget exhaustion")
    result = model.getExpectations()
    z = result["Z"]["E"]
    w = {k: result["W"][i]["E"] for i, k in enumerate(y)}
    return _linear(y, z, w, _info("mofapy2", hp, "native" if passed else "cap",
                                  n, passed, evidence["last"], unit="sweeps"))


def _mojitoo(views, seed, hp, workdir):
    import pandas as pd
    from sklearn.decomposition import PCA
    _check(hp.get("corr_pval", 0.05) == 0.05 and hp.get("min_sig_components", 4) == 4
           and hp.get("input_dims") in (None, WIDTH), "Unexpected MOJITOO configuration")
    samples = [f"s{i}" for i in range(next(iter(views.values())).shape[0])]
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or workdir) as tmp:
        args = []
        for i, x in enumerate(views.values()):
            pcs = PCA(n_components=WIDTH, random_state=seed).fit_transform(x)
            file = Path(tmp) / f"view{i}.tsv"
            pd.DataFrame(pcs, index=samples).to_csv(file, sep="\t")
            args.append(str(file))
        out = Path(tmp) / "scores.tsv"
        proc = subprocess.run(
            [os.environ.get("CLING_RSCRIPT") or "Rscript",
             str(Path(__file__).resolve().parents[4] / "analysis/official_mojitoo.R"),
             os.environ["MOJITOO_UPSTREAM"], str(out), *args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(proc.stdout, flush=True)
        if proc.returncode:
            if "length(sig_idx) not greater than 3" in proc.stdout:
                raise NoEmbedding("MOJITOO returned fewer than four significant axes")
            raise RuntimeError(f"Official R MOJITOO failed ({proc.returncode}): {proc.stdout[-1600:]}")
        table = pd.read_csv(out, sep="\t", index_col=0)
        _check(table.index.tolist() == samples, "MOJITOO changed sample order")
        z = table.to_numpy(dtype=np.float64)
    _check(4 <= z.shape[1] <= WIDTH and np.isfinite(z).all(), "Invalid MOJITOO scores")
    return dict(Z=z, W=None, r2=None, info=_info("official_R_MOJITOO", hp, "BH_selection",
                upstream=UPSTREAM, n_pcs_per_view=WIDTH, selected=int(z.shape[1])))


def _multigrate(views, seed, hp):
    import anndata
    import multigrate as mtg
    import scvi
    import torch
    from common.methods.multigrate import _make_masked_inference_input, _mask_fractions
    # The archived MOFA-generator task predated the explicit early-stopping key.
    # Resolve that task to the original 4000 fixed epochs, with no silent retry.
    full = hp["train_size"] == 1.
    hp.setdefault("early_stopping", not full)
    hp.setdefault("early_stopping_patience", 10)
    _check(hp.get("device", "cpu") == "cpu" and hp["likelihood"] == "gaussian"
           and hp["max_epochs"] == 4000 and hp["n_layers"] == 2 and hp["n_hidden"] == 128
           and hp["train_size"] in (0.9, 1.) and hp["early_stopping"] == (not full)
           and hp["early_stopping_patience"] == 10 and hp.get("n_epochs_kl_warmup") is None
           and hp["batch_size"] == 256 and hp["lr"] == 0.0005
           and hp["loss_coefs"] == dict(kl=0.001 if full else 0.00001, integ=0),
           "Unexpected Multigrate task")
    scvi.settings.seed = seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    y = _center(views)
    n = next(iter(y.values())).shape[0]
    samples = [f"S{i:06d}" for i in range(n)]
    adatas = []
    arrays = []
    for i, x in enumerate(y.values()):
        arrays.append(x.astype(np.float32, copy=False))
        obj = anndata.AnnData(X=arrays[-1])
        obj.obs_names = samples
        obj.var_names = [f"M{i}_f{j:06d}" for j in range(x.shape[1])]
        adatas.append([obj])
    frac = _mask_fractions(arrays)
    _check(frac["patched_all_views_present"] == 1., "Unexpected empty simulation row")
    ad = mtg.data.organize_multimodal_anndatas(adatas=adatas, layers=[[None] for _ in y])
    _check(ad.obs_names.tolist() == samples, "Multigrate changed sample order")
    ad.obs["size_factors"] = 1.
    mtg.model.MultiVAE.setup_anndata(ad, size_factor_key="size_factors")
    model = mtg.model.MultiVAE(
        ad, losses=["mse"] * len(y), loss_coefs=dict(hp["loss_coefs"]), z_dim=WIDTH,
        n_layers_encoders=[hp["n_layers"]] * len(y), n_layers_decoders=[hp["n_layers"]] * len(y),
        n_hidden_encoders=[hp["n_hidden"]] * len(y), n_hidden_decoders=[hp["n_hidden"]] * len(y))
    model.module._get_inference_input = types.MethodType(
        _make_masked_inference_input(model.module), model.module)
    model.train(max_epochs=hp["max_epochs"], lr=hp["lr"], accelerator="cpu",
                train_size=hp["train_size"], early_stopping=hp["early_stopping"],
                early_stopping_patience=hp["early_stopping_patience"], batch_size=hp["batch_size"])
    model.get_model_output(ad)
    z = np.asarray(ad.obsm["X_multigrate"], dtype=np.float64)
    _check(ad.obs_names.tolist() == samples and z.shape == (n, WIDTH) and np.isfinite(z).all(),
           "Invalid Multigrate embedding")
    for key in ("elbo_train", "reconstruction_loss_train", "reconstruction_loss", "train_loss_epoch"):
        if key in model.history:
            loss = np.asarray(model.history[key], dtype=float).ravel()
            if len(loss):
                break
    else:
        raise RuntimeError("Missing Multigrate training evidence")
    _check(np.isfinite(loss).all() and len(loss) <= hp["max_epochs"], "Invalid training history")
    _check(not full or len(loss) == hp["max_epochs"], "Short Multigrate fixed-epoch run")
    reason = "fixed_budget" if full else "early_stopping" if len(loss) < hp["max_epochs"] else "cap"
    return dict(Z=z, W=None, r2=None, info=_info(
        "multigrate", hp, reason, len(loss), None, unit="epochs", loss_key=key,
        final_training_loss=float(loss[-1]), mask_fractions=frac, mask_patch_applied=True,
        early_stopped=reason == "early_stopping", width=WIDTH))


def _muvi(views, seed, hp):
    import muvi
    _check(hp.get("normalize", True) and hp.get("device", "cpu") == "cpu"
           and hp.get("prior_masks") is None and hp.get("prune_threshold") is None,
           "MuVI requires the unsupervised, full-width CPU settings")
    y = _center(views)
    # MuVI fits in per-view normalized units. Return loadings in the original
    # measurement units, including for the single-factor variance criterion.
    sd = {k: float(np.std(x)) for k, x in y.items()}
    _check(all(a > 0 and np.isfinite(a) for a in sd.values()), "Invalid view scale")
    model = muvi.MuVI(
        observations={k: x.copy() for k, x in views.items()}, n_factors=WIDTH,
        view_names=list(views), prior_masks=None, likelihoods=hp.get("likelihoods"),
        normalize=True, device="cpu")
    model.fit(seed=seed)
    z = np.asarray(model.get_factor_scores())
    loads = model.get_factor_loadings()
    w = {k: np.asarray(loads[k]).T * sd[k] for k in y}
    log = getattr(model, "_training_log", None) or {}
    n = int(log["n_iter"]) if log.get("n_iter") is not None else None
    budget = int(log["n_epochs"]) if log.get("n_epochs") is not None else None
    reason = "native_end"
    if n is not None and budget is not None:
        reason = "early_stopping" if n < budget else "epoch_budget"
    return _linear(y, z, w, _info("muvi", hp, reason, n, None, unit="epochs",
                                  max_epochs=budget))


def run(views, seed, method, hparams, workdir):
    """Fit the supplied archived configuration and return full native axes."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    x = {k: np.asarray(views[k]) for k in sorted(views)}
    _check(len(x) == 3 and len(set(a.shape[0] for a in x.values())) == 1, "Unaligned views")
    hp = dict(hparams)
    if method == "mojitoo":
        return _mojitoo(x, seed, hp, workdir)
    return {"mofa": _mofa, "muvi": _muvi, "pca": _pca, "multigrate": _multigrate}[method](x, seed, hp)
