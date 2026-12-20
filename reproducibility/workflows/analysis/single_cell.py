"""Individual official scIB metrics on a cell-indexed embedding and matching reference."""
import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def read_embedding(path, key):
    with np.load(path, allow_pickle=False) as payload:
        z = np.asarray(payload[key], dtype=np.float32)
        cells = pd.Index(payload["samples"].astype(str))
    if z.ndim != 2 or len(z) != len(cells) or cells.has_duplicates or not np.isfinite(z).all():
        raise ValueError(f"Invalid embedding or sample identities in {path}")
    return z, cells


def reference_pca(directory, cells):
    views = []
    for p in sorted(directory.glob("view_*.tsv")):
        view = pd.read_csv(p, sep="\t", index_col=0).loc[cells]
        views.append(view.fillna(view.median()).fillna(0.0).to_numpy(dtype=np.float32))
    if not views:
        raise ValueError("A pre-integration representation is required for PCR")
    return PCA(n_components=50, svd_solver="full").fit_transform(np.concatenate(views, axis=1))


def evaluate(a):
    z, cells = read_embedding(a.embedding, a.key)
    obs = pd.read_csv(a.metadata, sep="\t", index_col=0)
    if obs.index.has_duplicates or set(obs.index) != set(cells):
        raise ValueError("Metadata and embedding must represent the identical, uniquely indexed cells")
    if a.stratum_column:
        obs = obs.loc[obs[a.stratum_column].astype(str) == a.stratum_value]
    required = [a.label] if a.batch is None else [a.label, a.batch]
    obs = obs.reindex(cells)[required].dropna()
    z = z[cells.get_indexer(obs.index)]
    labels = pd.Categorical(obs[a.label]).codes
    if (not a.batch_only and len(np.unique(labels)) < 2) or len(z) < 90:
        raise ValueError("Too few cells or reference classes for the benchmark")
    # Exact Euclidean neighbors, includes self, with standard scib-metrics widths.
    nn = NearestNeighbors(n_neighbors=90, metric="euclidean", n_jobs=1).fit(z)
    distances, indices = nn.kneighbors(z)
    all_neighbors = NeighborsResults(indices=indices, distances=distances)
    metrics = {}
    if not a.batch_only:
        graph = all_neighbors.subset_neighbors(15)
        metrics = scib_metrics.nmi_ari_cluster_labels_leiden(graph, labels, optimize_resolution=True, seed=42)
        metrics["asw_label"] = scib_metrics.silhouette_label(z, labels)
        metrics["clisi"] = scib_metrics.clisi_knn(all_neighbors, labels)
        metrics["graph_connectivity"] = scib_metrics.graph_connectivity(graph, labels)
    n_batches = 1
    if a.batch:
        batches = pd.Categorical(obs[a.batch]).codes
        n_batches = len(np.unique(batches))
        if n_batches < 2:
            raise ValueError("Batch metrics require at least two observed batches")
        metrics["asw_batch"] = scib_metrics.silhouette_batch(z, labels, batches)
        metrics["ilisi"] = scib_metrics.ilisi_knn(all_neighbors, batches)
        metrics["kbet_per_label"] = scib_metrics.kbet_per_label(all_neighbors.subset_neighbors(50), batches, labels)
        if not a.batch_only:
            metrics["isolated_label_asw"] = scib_metrics.isolated_labels(z, labels, batches)
        baseline = reference_pca(a.preprocessed, obs.index)
        metrics["pcr_comparison"] = scib_metrics.pcr_comparison(baseline, z, batches, categorical=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "method", "fit_seed", "width", "cells",
                                                "batches", "metric", "score", "scib_metrics"])
        writer.writeheader()
        for name, score in metrics.items():
            writer.writerow(dict(dataset=a.dataset, method=a.method, fit_seed=a.seed, width=z.shape[1],
                                 cells=len(z), batches=n_batches, metric=name, score=float(score),
                                 scib_metrics=version("scib-metrics")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("method")
    p.add_argument("embedding", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--key", default="Z")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--batch")
    p.add_argument("--preprocessed", type=Path)
    p.add_argument("--stratum-column", help="Optional metadata column for a subgroup-specific graph")
    p.add_argument("--stratum-value")
    p.add_argument("--batch-only", action="store_true", help="Evaluate ASW batch, iLISI, kBET and PCR within the group")
    args = p.parse_args()
    if args.batch and not args.preprocessed:
        p.error("--batch requires --preprocessed for the pre-integration PCR baseline")
    if bool(args.stratum_column) != bool(args.stratum_value):
        p.error("--stratum-column and --stratum-value are supplied together")
    if args.batch_only and not args.batch:
        p.error("--batch-only requires --batch")
    evaluate(args)
