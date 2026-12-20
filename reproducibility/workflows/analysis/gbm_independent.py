"""Prepare patient-disjoint GBM splits, fit training embeddings and select ranks.

Inputs are the cBioPortal Firehose legacy raw molecular tables and a separate
Brennan sample annotation file for the supervised SOFA comparison. The fit
stage uses the method adapters in benchmarks/common, selected via
--benchmarks. Keep individual-level outputs in a private working directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd


FILES = {"expression": "data_mrna_affymetrix_microarray.txt",
         "hm27": "data_methylation_hm27.txt", "hm450": "data_methylation_hm450.txt"}
METHODS = ("cling", "mofa", "muvi", "pca", "sofa")
RANKS = (15, 30)
SEED = 1701


def read_view(path, methylation, sample_columns=None):
    df = pd.read_csv(path, sep="\t", na_values=["NA", "NaN"], low_memory=False)
    samples = [c for c in df if c.startswith("TCGA-")] if sample_columns is None else list(sample_columns)
    y = df.set_index("Hugo_Symbol")[samples].groupby(level=0, sort=False).mean()
    if methylation:
        beta = y.clip(0.001, 0.999)
        y = np.log2(beta / (1.0 - beta))
    return y


def partition(samples):
    # Outcome-independent permutation shared by all methods. IDs are unique
    # primary tumor cases verified against both assay headers.
    ordered = sorted(samples, key=lambda s: hashlib.sha256(f"CLING2-1701|{s[:12]}".encode()).digest())
    n = len(ordered)
    return {"train": ordered[:int(0.70*n)], "validation": ordered[int(0.70*n):int(0.85*n)],
            "test": ordered[int(0.85*n):]}


def prepare(args):
    args.work.mkdir(parents=True, exist_ok=False)
    mats = {k:read_view(args.raw / file, k != "expression") for k,file in FILES.items()}
    legacy = set(mats["expression"].columns) & set(mats["hm27"].columns)
    legacy_people = {s[:12] for s in legacy}
    primary = [s for s in legacy if s[13:15] == "01"]
    split = partition(primary)
    split["platform_test"] = sorted(s for s in set(mats["expression"].columns) & set(mats["hm450"].columns)
                                    if s[:12] not in legacy_people and s[13:15] == "01")
    people = [s[:12] for rows in split.values() for s in rows]
    if len(set(people)) != len(people):
        raise ValueError("A patient occurs multiple times or crosses split boundaries.")
    n_features = 5000
    coverage = {}
    view_arrays = {name: {} for name in split}
    preprocessing = {}
    for view, source in (("expression","expression"), ("methylation","hm27")):
        raw_train = mats[source][split["train"]].T
        candidates = raw_train.loc[:,raw_train.isna().mean() <= .20]
        features = candidates.var().sort_values(ascending=False, kind="stable").head(n_features).index
        train = raw_train[features]
        median = train.median()
        imputed = train.fillna(median)
        mean, sd = imputed.mean(), imputed.std().replace(0,1)
        preprocessing[view+"_names"] = features.to_numpy(dtype=str)
        for key, arr in [("median",median), ("mean",mean), ("sd",sd)]:
            preprocessing[view+"_"+key] = arr.to_numpy()
        for section, samples in split.items():
            table = mats["hm450"] if source == "hm27" and section == "platform_test" else mats[source]
            selected = table.reindex(features)[samples].T
            view_arrays[section][view] = ((selected.fillna(median)-mean)/sd).to_numpy()
            # Recover the observation mask for cross-platform out-of-sample
            # projection. A feature absent from HM450 contributes no evidence.
            view_arrays[section][view+"_available"] = selected.notna().to_numpy()
            coverage[f"{section}/{view}"] = {"features_present":int(features.isin(table.index).sum()),
                                             "valid_entries_fraction":float(selected.notna().to_numpy().mean())}
        preprocessing[view+"_score_mask"] = np.random.default_rng(SEED+(view=="methylation")).permutation(n_features)[:n_features//10]
    for section, arrays in view_arrays.items():
        np.savez_compressed(args.work/(section+".npz"), **arrays)
    np.savez_compressed(args.work/"preprocessing.npz", **preprocessing)
    (args.work/"splits.json").write_text(json.dumps(split,indent=2))
    manifest = {"sizes":{k:len(v) for k,v in split.items()}, "missingness":coverage,
                "inputs":{name:hashlib.sha256((args.raw/file).read_bytes()).hexdigest() for name,file in FILES.items()}}
    (args.work/"manifest.json").write_text(json.dumps(manifest,indent=2))
    annotations = pd.read_csv(args.brennan,sep="\t",comment="#",dtype=str)
    guide = annotations.set_index("SAMPLE_ID")["G_CIMP_METHYLATION"].reindex(split["train"])
    # The binary guide accepts only known labels; all others are masked.
    guide = guide.where(guide.isin(["G-CIMP","non-G-CIMP"]))
    guide.rename("gcimp").to_frame().to_csv(args.work/"train_guide.tsv",sep="\t")


def read_arrays(work, section):
    with np.load(work/(section+".npz")) as packed:
        return {k:packed[k] for k in packed.files}


def project(y, available, w):
    """Least squares on the frozen loadings, using observed view features."""
    if available.all():
        return np.linalg.lstsq(w, y.T, rcond=1e-8)[0].T
    # Group rows with the same pattern to reuse each solve; stable order.
    masks, group = np.unique(available, axis=0, return_inverse=True)
    out = np.empty((len(y),w.shape[1]))
    for g, mask in enumerate(masks):
        rows = group == g
        if not mask.any():
            raise ValueError("No features observed for patient")
        out[rows] = np.linalg.lstsq(w[mask], y[rows][:,mask].T, rcond=1e-8)[0].T
    return out


def fit(args):
    import yaml
    sys.path.insert(0, str(args.benchmarks))
    from common.methods import get_adapter

    method = args.method
    k = args.rank
    config = yaml.safe_load((args.benchmarks/"real_gbm/configs/methods.yaml").read_text())["methods"][method]
    train = read_arrays(args.work, "train")
    data = {m:train[m] for m in ("expression","methylation")}
    params = config["hparams"].copy()
    if args.prior != "primary":
        if method != "cling":
            raise ValueError("The specified prior applies only to CLING.")
        a, b = (0.5,1.0) if "default_alpha" in args.prior else (0.1,0.1)
        rate = 1.0 if "strong_delta" in args.prior else 2.5
        params["priors"] = {"shrinkage":{"a1":3.0,"a2":3.0,"b1":rate,"b2":rate},
                            "precision":{"a_alpha":a,"b_alpha":b}}
    kwargs = {"ann":pd.read_csv(args.work/"train_guide.tsv",sep="\t", index_col=0)} if method == "sofa" else {}
    start = time.perf_counter()
    res = get_adapter(method).fit(data, K_max=k, hparams=params, seed=SEED, **kwargs)
    seconds = time.perf_counter()-start
    if not res.success or len(res.W) != 2:
        raise RuntimeError("invalid fit")
    if method == "cling" and not res.converged:
        raise RuntimeError("CLING hit the safety cap before the stability criterion passed")
    z = np.asarray(res.Z, dtype=float)
    # Every method uses the single-factor explained variance of Appendix A.5:
    # the share of each standardized training view that a factor reproduces on its own.
    weights = [np.asarray(w, dtype=float) for w in res.W]
    scores = []
    for m,w in zip(("expression","methylation"),weights):
        y = train[m]
        explained = 2*np.sum((z.T@y)*w.T,axis=1)-(z*z).sum(axis=0)*(w*w).sum(axis=0)
        scores.append(explained/np.sum(y*y))
    strength = np.max(scores,axis=0)
    keep = strength >= .01
    if not keep.any():
        keep[np.argmax(strength)] = True
    w = np.concatenate(weights,axis=0)[:,keep]
    offsets = np.cumsum([0]+[len(ww) for ww in weights])
    val = read_arrays(args.work,"validation")
    y = np.concatenate([val["expression"], val["methylation"]],axis=1)
    present = np.concatenate([val["expression_available"],val["methylation_available"]],axis=1)
    with np.load(args.work/"preprocessing.npz") as p:
        withheld = np.concatenate([p[m+"_score_mask"]+offsets[i] for i,m in enumerate(("expression","methylation"))])
    observed = present.copy()
    observed[:,withheld] = False
    z_val = project(y,observed,w)
    error = (y[:,withheld] - z_val@w[withheld].T)**2
    val_loss = np.mean([error[:,i*500:(i+1)*500][present[:,withheld[i*500:(i+1)*500]]].mean() for i in range(2)])
    state = {"w":w, "keep":keep, "strength":strength}
    for section in ("train","validation","test","platform_test"):
        x = read_arrays(args.work, section)
        full = np.concatenate([x["expression"],x["methylation"]],axis=1)
        available = np.concatenate([x["expression_available"],x["methylation_available"]],axis=1)
        state[section] = project(full,available,w)
    name = f"{method}-{k}" if args.prior == "primary" else f"{method}-{k}-{args.prior}"
    destination = args.output or args.work
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination/(name+".npz"), **state)
    if args.save_unpruned:
        np.savez_compressed(destination/(name+"-unpruned.npz"),
                            w=np.concatenate(weights, axis=0), strength=strength,
                            Z_full=z, r2=res.var_expl_per_factor_view)
    info = {"method":method, "requested_K":k, "retained_K":int(keep.sum()), "validation_MSE":float(val_loss),
            "seconds":seconds, "process_peak_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024),
            "converged":getattr(res,"converged",None), "sweeps":getattr(res,"n_iterations",None),
            "seed":SEED,"parameters":params, "python":sys.version.split()[0],"numpy":np.__version__,
            "package_versions":{}}
    from importlib.metadata import version, PackageNotFoundError
    for package in ("mofapy2","muvi","biosofa","torch","numpy","scipy","scikit-learn"):
        try:
            info["package_versions"][package]=version(package)
        except PackageNotFoundError:
            pass
    (destination/(name+".json")).write_text(json.dumps(info,indent=2,default=float))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--raw",required=True,type=Path)
    prep.add_argument("--brennan",required=True,type=Path)
    fitp = subs.add_parser("fit")
    fitp.add_argument("--benchmarks",required=True,type=Path)
    fitp.add_argument("--method",choices=METHODS,required=True)
    fitp.add_argument("--output", type=Path, help="Optional private fit directory separate from the prepared inputs")
    fitp.add_argument("--save-unpruned", action="store_true", help="Save complete native loading columns for threshold sensitivity")
    fitp.add_argument("--prior", choices=("primary", "default_alpha", "strong_delta",
                                           "default_alpha_strong_delta"), default="primary")
    fitp.add_argument("--rank",type=int,choices=RANKS,required=True)
    for sub in (prep,fitp):
        sub.add_argument("--work",required=True,type=Path)
    args = p.parse_args()
    if args.action=="prepare":
        prepare(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
