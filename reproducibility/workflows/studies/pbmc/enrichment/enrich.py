"""PBMC signed Hallmark enrichment and loading stability for Figure C.12.

Use verify for the bundled aggregate replay. Fresh evaluation uses the same
controlled fits as Table C.9. See README.md for the task index map.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "benchmarks/real_pbmc_multiome/data"
DATA = Path(os.environ.get("CLING_PBMC_DATA", BENCH / "processed"))
GMT = Path(os.environ.get("GMT", Path.home() / ".cache/gseapy/Enrichr.MSigDB_Hallmark_2020.gmt"))
TERMS = [
    "TNF-alpha Signaling via NF-kB",
    "Inflammatory Response",
    "IL-6/JAK/STAT3 Signaling",
    "Interferon Gamma Response",
    "Interferon Alpha Response",
    "Complement",
    "Allograft Rejection",
    "IL-2/STAT5 Signaling",
]
SEEDS = range(25)
N, D, K, FULL = 12012, 2000, 12, 30
IDX = ["factor", "term"]
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def check(test, why):
    if not test:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def publish(name, obj):
    path = OUT / name
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    s = (
        obj.to_csv(index=False, lineterminator="\n")
        if isinstance(obj, pd.DataFrame)
        else (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    )
    blob = s.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(blob)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            check(path.read_bytes() == blob, "Different existing result at " + name)
    return hashlib.sha256(blob).hexdigest()


def readcsv(p):
    return pd.read_csv(p, float_precision="round_trip", keep_default_na=False)


def cohort():
    rows = []
    for s in SEEDS:
        path = ROOT / f"runs/{s}/cling.json"
        f = json.loads(path.read_text())
        solver = f["solver"]
        check(
            f["method"] == "cling"
            and f["initial_K"] == FULL
            and f["K"] == K
            and f["prior_shape"] == 3
            and f["prior_rate"] == 1
            and f["ceiling"] == 48000,
            f"Wrong CLING configuration {s}",
        )
        t, value = int(solver["n_iterations"]), float(solver["final_elbo"])
        check(
            int(f.get("seed", s)) == s
            and solver["reason"] != "cap"
            and solver["quick"] == t
            and np.isfinite(value)
            and solver["log"][-1][0] == t
            and solver["log"][-1][1] == value
            and solver["log"][-1][2],
            f"Unqualified fit {s}",
        )
        rows.append(dict(seed=s, final_elbo=value, stop=t, reason=solver["reason"], record_sha=sha(path)))
    ref = max(SEEDS, key=lambda s: rows[s]["final_elbo"])
    return ref, rows


def features():
    with np.load(DATA / "view_rna.npz", allow_pickle=False) as f:
        names = f["feature_names"].astype(str)
        ids = f["feature_ids"].astype(str)
        cells = f["samples"].astype(str)
    check(
        len(set(names)) == len(set(ids)) == len(names) == len(ids) == D
        and len(set(cells)) == len(cells) == N,
        "Input dimensions or duplicate labels",
    )
    return names, cells


def library(names):
    sets = {
        k: set(gs) for k, _, *gs in (line.rstrip().split("\t") for line in GMT.read_text().splitlines())
    }
    masks = {k: np.array([g in gs for g in names]) for k, gs in sets.items()}
    eligible = {k: m for k, m in masks.items() if 15 <= m.sum() <= 500}
    check(len(sets) == 50 and len(eligible) == 31 and set(TERMS) <= set(eligible), "Unexpected eligibility")
    return eligible, {k: int(m.sum()) for k, m in masks.items()}


def fitpath(s):
    return ROOT / f"private/{s}/cling.npz"


def load_fit(s, cells):
    record = json.loads((ROOT / f"runs/{s}/cling.json").read_text())
    check(sha(fitpath(s)) == record["embedding_sha"], f"Fit checksum {s}")
    with np.load(fitpath(s), allow_pickle=False) as f:
        check(float(f["final_elbo"]) == record["solver"]["final_elbo"], f"ELBO mismatch {s}")
        check(np.array_equal(cells, f["samples"].astype(str)), f"Cell order {s}")
        r = f["r2"].astype(float)
        idx = f["kept"]
        z, full = f["Z"].astype(float), f["Z_full"].astype(float)
        wr, wa = f["W_full_rna"].astype(float), f["W_full_atac"].astype(float)
    check(
        wr.shape == wa.shape == (D, FULL)
        and full.shape == (N, FULL)
        and z.shape == (N, K)
        and r.shape == (FULL, 2)
        and all(np.isfinite(a).all() for a in (z, full, wr, wa, r)),
        f"Fit dimensions or values {s}",
    )
    check(
        idx.dtype.kind in "iu"
        and np.array_equal(idx, np.flatnonzero(r.max(1) >= 0.01))
        and np.array_equal(z, full[:, idx]),
        f"Retention or native scores differ {s}",
    )
    return dict(z=z, r2=r[idx], kept=idx, rna=wr[:, idx], atac=wa[:, idx])


def unit(x):
    norm = np.linalg.norm(x, axis=0)
    check((norm > 0).all() and np.isfinite(norm).all(), "Degenerate loading or score")
    return x / norm


def match(a, b):
    cc = unit(a).T @ unit(b)
    rows, idx = linear_sum_assignment(-np.abs(cc))
    check(np.array_equal(rows, np.arange(a.shape[1])) and a.shape == b.shape, "Invalid assignment")
    return idx, cc[rows, idx]


def all_matches(fits, ref):
    anchors, pairs = [], []
    w = {s: f["rna"] for s, f in fits.items()}
    z = {s: unit(f["z"] - f["z"].mean(0)) for s, f in fits.items()}
    assigned = {s: match(w[ref], w[s]) for s in fits}
    for s, (order, c) in assigned.items():
        for k, j in enumerate(order):
            a, b = w[ref][:, k], w[s][:, j] * np.sign(c[k])
            anchors.append(
                dict(
                    seed=s,
                    reference_factor=k + 1,
                    raw_factor=j + 1,
                    signed_cosine=c[k],
                    absolute_cosine=abs(c[k]),
                    rank_spearman=np.corrcoef(rankdata(a), rankdata(b))[0, 1],
                    identical_order=np.array_equal(np.argsort(-a), np.argsort(-b)),
                )
            )
    for a, b in itertools.combinations(fits, 2):
        idx, c = match(w[a], w[b])
        cc = 1.0 - cdist(w[a].T, w[b].T, metric="cosine")
        x, y = linear_sum_assignment(-np.abs(cc))
        check(np.array_equal(idx, y) and np.max(np.abs(cc[x, y] - c)) < 1e-12, "Cosine cross-check failed")
        corr = z[a].T @ z[b]
        _, zi = linear_sum_assignment(-np.abs(corr))
        ia, ca = assigned[a]
        ib, cb = assigned[b]
        inv = np.argsort(ia)
        for i, j in enumerate(idx):
            k = inv[i]
            pairs.append(
                dict(
                    seed_a=a,
                    seed_b=b,
                    factor_a=i + 1,
                    factor_b=j + 1,
                    reference_factor=k + 1,
                    signed_cosine=c[i],
                    absolute_cosine=abs(c[i]),
                    score_match=j == zi[i],
                    score_pearson=corr[i, j],
                    anchor_consistent=(ib[k] == j and np.sign(c[i]) == np.sign(ca[k]) * np.sign(cb[k])),
                )
            )
    return pd.DataFrame(anchors), pd.DataFrame(pairs)


def independent(w, mask):
    # Rank descending, then test both tails by a weighted running sum.
    ix = np.argsort(-w, kind="stable")
    hit = mask[ix]
    weight = abs(w[ix])
    path = np.cumsum(np.where(hit, weight / weight[hit].sum(), -1.0 / (~hit).sum()))
    check(abs(path[-1]) < 1e-10, "Enrichment running sum does not close")
    k = int(np.abs(path).argmax())
    edge = ix[hit & (np.arange(len(w)) <= k)] if path[k] > 0 else ix[hit & (np.arange(len(w)) > k)][::-1]
    return float(path[k]), edge


def enrich(gp, genes, w, masks, perms, random_seed):
    rank = pd.DataFrame({"gene": genes, "score": w.copy()}).sort_values("score", ascending=False)
    res = gp.prerank(
        rnk=rank,
        gene_sets=str(GMT),
        min_size=15,
        max_size=500,
        permutation_num=perms,
        weight=1.0,
        threads=2,
        seed=random_seed,
        outdir=None,
        no_plot=True,
        verbose=False,
    )
    d = res.res2d.rename(
        columns={
            "Term": "term",
            "ES": "es",
            "NOM p-val": "nom_p",
            "FDR q-val": "fdr_q",
            "Lead_genes": "lead_genes",
        }
    )
    d = d[["term", "es", "NES", "nom_p", "fdr_q", "lead_genes"]].copy()
    check(len(d) == 31 and set(d.term) == set(masks), "Unexpected set returned by GSEApy")
    for key in ("es", "NES", "nom_p", "fdr_q"):
        d[key] = d[key].astype(float)
    d["overlap_size"] = [int(masks[t].sum()) for t in d.term]
    d["ties"] = len(w) - len(np.unique(w))
    d["ranking_sha"] = digest(np.argsort(-w, kind="stable"))
    idx = [independent(w, masks[t]) for t in d.term]
    d["abs_error"] = np.abs(d.es.to_numpy() - [v for v, _ in idx])
    d["same_edge"] = [str(g) == ";".join(genes[edge]) for g, (_, edge) in zip(d.lead_genes, idx)]
    d["n_edge"] = [len(edge) for _, edge in idx]
    d["edge_digest"] = [hashlib.sha256(str(g).encode()).hexdigest() for g in d.lead_genes]
    return d.drop(columns="lead_genes")


def spec(task, ref):
    return (
        task if task < 25 else ref,
        task - 24 if 25 <= task < 34 else 0,
        100000 if task >= 34 else 10000,
        [task - 34] if task >= 34 else list(range(K)),
    )


def process(task):
    import gseapy as gp

    check(gp.__version__ == "1.2.1", "Expected GSEApy 1.2.1")
    ref, records = cohort()
    genes, cells = features()
    masks, overlap = library(genes)
    s, perm, nperm, which = spec(task, ref)
    raw = load_fit(s, cells)["rna"]
    anchor = load_fit(ref, cells)["rna"] if s != ref else raw
    order, cos = match(anchor, raw)
    if s == ref:
        check(np.array_equal(order, np.arange(K)) and min(cos) > 1 - 1e-12, "Reference mismatch")
    frames = []
    for k in which:
        j = order[k]
        d = enrich(gp, genes, raw[:, j] * np.sign(cos[k]), masks, nperm, perm)
        d.insert(0, "factor", k + 1)
        d["raw_factor"] = int(j + 1)
        d["orientation"] = int(np.sign(cos[k]))
        d["reference_cosine"] = float(abs(cos[k]))
        d["seed"] = s
        d["perm_seed"] = perm
        d["permutations"] = nperm
        frames.append(d)
        print("task", task, "factor", k + 1, flush=True)
    tables = {f"tasks/{task}.csv": pd.concat(frames, ignore_index=True)}
    if task == 0:
        fits = {i: load_fit(i, cells) for i in SEEDS}
        tables["anchor.csv"], tables["loading_pairs.csv"] = all_matches(fits, ref)
    files = {name: publish(name, df) for name, df in tables.items()}
    meta = dict(
        task=task,
        ref=ref,
        seed=s,
        perm_seed=perm,
        permutations=nperm,
        cohort=records,
        gmt=sha(GMT),
        overlap=overlap,
        genes=digest(genes),
        rna=digest(raw),
        reference_rna=digest(anchor),
        gseapy=gp.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        code=CODE,
        files=files,
    )
    publish(f"tasks/{task}.json", meta)
    print("done", task, "reference", ref, flush=True)


def magnitudes(fits, ref, cells):
    rows = []
    for m, view in enumerate(["atac", "rna"]):
        path = DATA / f"view_{view}.npz"
        with np.load(path, allow_pickle=False) as dat:
            check(np.array_equal(cells, dat["samples"].astype(str)), "View row ordering")
            x = dat["X"].astype(float)
        check(x.shape == (N, D) and np.isfinite(x).all(), "Processed data dimensions")
        expected = digest(x)
        for seed in fits:
            record = json.loads((ROOT / f"runs/{seed}/cling.json").read_text())
            check(record["input_digest"][view] == expected, "View differs from fitted data")
        x -= x.mean(0)
        denom = np.sum(x * x)
        for s, f in fits.items():
            w, z = f[view], f["z"]
            gain = (
                2 * np.sum((z.T @ x) * w.T, axis=1) - np.sum(z * z, axis=0) * np.sum(w * w, axis=0)
            ) / denom
            check(np.max(abs(np.clip(gain, 0, 1) - f["r2"][:, m])) < 1e-8, "Saved R2 mismatch")
            for k, val in enumerate(gain):
                if s == ref:
                    direct = 1.0 - np.sum((x - np.outer(z[:, k], w[:, k])) ** 2) / denom
                    check(abs(direct - val) < 1e-10, "Reference reconstruction mismatch")
                    val = direct
                rows.append(
                    dict(
                        seed=s,
                        view=view,
                        factor=k + 1,
                        source_factor=int(f["kept"][k] + 1),
                        r2=val,
                        saved_r2=f["r2"][k, m],
                        loading_norm=np.linalg.norm(w[:, k]),
                        score_sd=z[:, k].std(),
                        direct_check=s == ref,
                    )
                )
    return pd.DataFrame(rows)


def validate_pairs(pairs):
    check(
        len(pairs) == 3600
        and set(zip(pairs.seed_a, pairs.seed_b)) == set(itertools.combinations(SEEDS, 2)),
        "Incomplete pairwise data",
    )
    for col in ["factor_a", "factor_b", "reference_factor"]:
        check(
            pairs.groupby(["seed_a", "seed_b"])[col].nunique().eq(K).all()
            and set(pairs[col]) == set(range(1, K + 1)),
            "Invalid pairwise assignment",
        )
    check(
        (pairs.absolute_cosine - abs(pairs.signed_cosine)).abs().max() < 1e-12
        and pairs.absolute_cosine.between(0, 1 + 1e-12).all(),
        "Invalid cosine range",
    )


def summarize(data, ref, pairs, anchor):
    validate_pairs(pairs)
    check(
        len(anchor) == 300
        and set(anchor.seed) == set(SEEDS)
        and all(
            anchor.groupby("seed")[k].nunique().eq(K).all() for k in ("reference_factor", "raw_factor")
        ),
        "Invalid reference matches",
    )
    check(
        data.fdr_q.between(0, 1).all()
        and data.nom_p.between(0, 1).all()
        and data.es.between(-1, 1).all()
        and np.isfinite(data.NES).all()
        and np.array_equal(np.sign(data.es), np.sign(data.NES)),
        "Unexpected enrichment result",
    )
    mapping = anchor.rename(columns={"reference_factor": "factor"})[
        ["seed", "factor", "raw_factor", "signed_cosine"]
    ]
    audit = data.merge(mapping, on=["seed", "factor"], suffixes=["", "_match"], validate="many_to_one")
    check(
        len(audit) == len(data)
        and (audit.raw_factor == audit.raw_factor_match).all()
        and (audit.orientation == np.sign(audit.signed_cosine)).all()
        and (audit.reference_cosine - abs(audit.signed_cosine)).abs().max() < 1e-12,
        "Assignment mismatch",
    )
    data = data.copy()
    data["hit"] = data.fdr_q < 0.05
    data["immune"] = data.term.isin(TERMS)
    primary = data[data.permutations == 10000]
    main = primary[primary.perm_seed == 0]
    perms = primary[primary.seed == ref]
    diag = data[data.permutations == 100000]
    check(
        len(main) == 9300 and len(perms) == 3720 and len(diag) == 372 and len(data) == 13020,
        "Incomplete primary or diagnostic data",
    )
    base = main[main.seed == ref].copy()
    check(
        len(base) == 372
        and base.term.nunique() == 31
        and set(TERMS) <= set(base.term)
        and base.factor.nunique() == K,
        "Incomplete reference data",
    )
    keys = set(itertools.product(range(1, K + 1), set(base.term)))
    for table, key, expected in [
        (main, "seed", SEEDS),
        (perms, "perm_seed", range(10)),
        (diag, "seed", [ref]),
    ]:
        check(set(table[key]) == set(expected), "Missing seed")
        for _, group in table.groupby(key):
            check(len(group) == len(keys) and set(zip(group.factor, group.term)) == keys, "Missing terms")

    check(
        diag.perm_seed.eq(0).all() and (data.abs_error < 1.0e-10).all() and data.same_edge.eq(True).all(),
        "Permutation or running-sum checks failed",
    )
    check(
        (data.groupby("term").overlap_size.nunique() == 1).all()
        and data.overlap_size.between(15, 500).all(),
        "Inconsistent tested gene sets",
    )
    check(
        (data.groupby(IDX + ["seed"]).ranking_sha.nunique() == 1).all(),
        "Different rankings across permutation controls",
    )
    rep = data[data.seed == ref].groupby(IDX)
    check(
        (rep.es.max() - rep.es.min()).abs().max() < 1e-12 and rep.edge_digest.nunique().eq(1).all(),
        "Permutation controls changed the observed enrichment score or leading edge",
    )

    # Annotate every reference result with the number of significant calls
    # across fits and across permutation seeds. Keep these checks separate.
    summary = base.copy()
    for prefix, table in [("fits", main), ("perms", perms)]:
        group = table.merge(base[IDX + ["NES"]], on=IDX, suffixes=["", "_ref"], validate="many_to_one")
        group["direction_hit"] = group.hit & (np.sign(group.NES) == np.sign(group.NES_ref))
        st = (
            group.groupby(IDX)
            .agg(
                hits=("hit", "sum"),
                min_q=("fdr_q", "min"),
                max_q=("fdr_q", "max"),
                same_direction_hits=("direction_hit", "sum"),
            )
            .add_prefix(prefix + "_")
            .reset_index()
        )
        summary = summary.merge(st, on=IDX, validate="one_to_one")
    summary = summary.merge(
        diag[IDX + ["NES", "fdr_q", "hit"]], on=IDX, suffixes=["", "_100k"], validate="one_to_one"
    )
    summary = summary.sort_values(["factor", "fdr_q", "term"])
    return summary[
        [
            "seed",
            "perm_seed",
            "permutations",
            "factor",
            "term",
            "overlap_size",
            "es",
            "NES",
            "nom_p",
            "fdr_q",
            "fits_hits",
            "fits_same_direction_hits",
            "perms_hits",
            "perms_min_q",
            "perms_max_q",
            "NES_100k",
            "fdr_q_100k",
        ]
    ].reset_index(drop=True)


def derive(evidence):
    fits = evidence["fit_checks"].sort_values("seed")
    check(
        fits.seed.tolist() == list(SEEDS)
        and np.isfinite(fits.final_elbo).all()
        and fits.stop.between(2000, 48000).all()
        and (fits.stop % 2000 == 0).all()
        and fits.reason.isin(["early_exit", "three_blocks", "qualified_at_cap"]).all(),
        "Incomplete or invalid fit selection records",
    )
    ref = int(fits.loc[fits.final_elbo.idxmax(), "seed"])
    summary = summarize(evidence["tests"], ref, evidence["loading_pairs"], evidence["anchor"])
    hits = summary[summary.fdr_q < 0.05]
    shown = hits[hits.term.isin(TERMS)]
    magn = evidence["magnitudes"]
    check(
        len(magn) == 2 * K * len(SEEDS)
        and set(zip(magn.seed, magn.factor, magn.view))
        == set(itertools.product(SEEDS, range(1, K + 1), ["rna", "atac"]))
        and np.isfinite(magn.r2).all()
        and (magn.r2.clip(0, 1) - magn.saved_r2).abs().max() < 1.0e-8
        and magn.groupby(["seed", "factor"]).r2.max().ge(0.01).all(),
        "Invalid variance summaries",
    )
    print(
        f"Reference fit {ref}, {len(summary)} tests, {len(hits)} significant pairs on "
        f"{hits.factor.nunique()} factors, {len(shown)} immune hits on {shown.factor.nunique()} factors."
    )
    print("Minimum matched absolute cosine", evidence["loading_pairs"].absolute_cosine.min())
    print(
        "Same calls across all 25 fits with fixed permutation seed",
        bool(summary.fits_hits.eq((summary.fdr_q < 0.05).astype(int) * 25).all()),
    )
    print(
        "Changed decisions at 100,000 permutations",
        int(((summary.fdr_q < 0.05) != (summary.fdr_q_100k < 0.05)).sum()),
    )
    result = {"hallmark-by-factor": summary, "significant-hallmarks": hits, "displayed-immune-hits": shown}
    result.update({f"factors/factor-{int(k):02d}": g for k, g in summary.groupby("factor")})
    return result


# The task tables below contain no cell-level data. Keep one row per test,
# including only one copy of the reference fit at permutation seed zero.
def store(folder, evidence):
    outputs = derive(evidence)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "factors").mkdir()
    for name, df in evidence.items():
        csv = df.to_csv(index=False, lineterminator="\n").encode()
        if name in ("tests", "loading_pairs"):
            (folder / (name + ".csv.gz")).write_bytes(gzip.compress(csv, mtime=0))
        else:
            (folder / (name + ".csv")).write_bytes(csv)
    for name, df in outputs.items():
        df.to_csv(folder / (name + ".csv"), index=False)


def verify(folder):
    evidence = {key: readcsv(folder / (key + ".csv")) for key in ("anchor", "fit_checks", "magnitudes")}
    evidence.update({key: readcsv(folder / (key + ".csv.gz")) for key in ("tests", "loading_pairs")})
    results = derive(evidence)
    for name, df in results.items():
        stored = readcsv(folder / (name + ".csv"))
        pd.testing.assert_frame_equal(df.reset_index(drop=True), stored, atol=1.0e-12, rtol=1.0e-12)
    complete = results["hallmark-by-factor"]
    matched = evidence["loading_pairs"]
    visible = results["displayed-immune-hits"]
    check(
        len(results["significant-hallmarks"]) == 11
        and len(visible) == 8
        and set(visible.factor) == {1, 12}
        and set(complete.seed) == {3}
        and set(results["significant-hallmarks"].factor) == {1, 2, 12},
        "Figure C.12 reference changed",
    )
    check(
        complete.fits_hits.eq((complete.fdr_q < 0.05).astype(int) * 25).all()
        and (complete.fits_same_direction_hits == complete.fits_hits).all()
        and (complete.fdr_q_100k.lt(0.05) == complete.fdr_q.lt(0.05)).all(),
        "Significance calls changed",
    )
    check(
        matched.absolute_cosine.min() > 0.99999 and matched.anchor_consistent.all(),
        "RNA loading stability changed",
    )
    mr = evidence["magnitudes"]
    variances = mr[mr.seed == 3].set_index(["factor", "view"]).r2 * 100
    check(
        f"{variances[1, 'rna']:.2f}" == "8.90"
        and f"{variances[12, 'rna']:.4f}" == "0.0033"
        and f"{variances[12, 'atac']:.2f}" == "1.68",
        "Reference variance changed",
    )


def collect(folder):
    ref, records = cohort()
    genes, cells = features()
    masks, overlap = library(genes)
    fits = {s: load_fit(s, cells) for s in SEEDS}
    hashes = {s: digest(f["rna"]) for s, f in fits.items()}
    parts = []
    for task in range(46):
        meta = json.loads((OUT / f"tasks/{task}.json").read_text())
        s, perm, nperm, which = spec(task, ref)
        check(
            meta["code"] == CODE
            and meta["task"] == task
            and meta["ref"] == ref
            and meta["cohort"] == records
            and meta["seed"] == s
            and meta["perm_seed"] == perm
            and meta["permutations"] == nperm
            and meta["gmt"] == sha(GMT)
            and meta["overlap"] == overlap
            and meta["genes"] == digest(genes)
            and meta["rna"] == hashes[s]
            and meta["reference_rna"] == hashes[ref]
            and meta["gseapy"] == "1.2.1",
            f"Inconsistent input for task {task}",
        )
        expected = {f"tasks/{task}.csv"} | ({"anchor.csv", "loading_pairs.csv"} if task == 0 else set())
        check(
            set(meta["files"]) == expected and all(sha(OUT / p) == h for p, h in meta["files"].items()),
            "Task output digest mismatch",
        )
        d = readcsv(OUT / f"tasks/{task}.csv")
        check(
            set(d.factor) == {k + 1 for k in which}
            and set(d.term) == set(masks)
            and (d.overlap_size == d.term.map(overlap)).all()
            and len(d) == 31 * len(which)
            and d.seed.eq(s).all()
            and d.perm_seed.eq(perm).all()
            and d.permutations.eq(nperm).all(),
            f"Unexpected results for task {task}",
        )
        parts.append(d)
    data = pd.concat(parts, ignore_index=True)

    evidence = dict(
        tests=data,
        anchor=readcsv(OUT / "anchor.csv"),
        loading_pairs=readcsv(OUT / "loading_pairs.csv"),
        magnitudes=magnitudes(fits, ref, cells),
        fit_checks=pd.DataFrame(records).drop(columns="record_sha"),
    )
    store(folder, evidence)


def main():
    global ROOT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "task", "collect"])
    parser.add_argument("index", type=int, nargs="?", choices=range(46))
    parser.add_argument("--results", type=Path, help="directory for verify or collect")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.results or HERE / "results")
        return
    os.umask(0o077)
    ROOT = Path(os.environ["CLING_WORK"]) / "pbmc_native"
    OUT = ROOT / "enrichment"
    if args.action == "task":
        check(args.index is not None, "Expected array index 0..45")
        process(args.index)
    else:
        collect(args.results or OUT / "results")


if __name__ == "__main__":
    main()
