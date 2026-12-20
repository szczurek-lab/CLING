"""Recompute signed full-cohort GBM GSEA, taxonomy, variance ranking and figure cells."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from studies.gbm.controlled.gbm_common import (
    OUT,
    Cohort,
    check,
    fit,
    manifest,
    publish,
    reference,
    save,
    sha,
    unit,
)

GMT = Path(os.environ["GBM_GMT"])
MOLEC = ["gcimp", "idh1", "methylation_status", "transcriptional_subtype", "mgmt"]
COVS = ["TSS", *MOLEC, "SEX", "AGE"]
FIG6_FACTORS = [16, 3, 13, 8, 5, 6, 20, 27, 12]
FIG6_TERMS = [
    "HALLMARK_" + s
    for s in (
        "E2F_TARGETS G2M_CHECKPOINT MITOTIC_SPINDLE MYC_TARGETS_V1 DNA_REPAIR "
        "INTERFERON_ALPHA_RESPONSE INTERFERON_GAMMA_RESPONSE EPITHELIAL_MESENCHYMAL_TRANSITION "
        "TNFA_SIGNALING_VIA_NFKB HYPOXIA INFLAMMATORY_RESPONSE OXIDATIVE_PHOSPHORYLATION "
        "FATTY_ACID_METABOLISM MTORC1_SIGNALING CHOLESTEROL_HOMEOSTASIS"
    ).split()
]
EMT = FIG6_TERMS[7]


def enrichment(gp, genes, w, sets, seed, permutations=10000):
    rank = (
        pd.DataFrame({"gene": genes, "score": w})
        .groupby("gene", as_index=False)["score"]
        .mean()
        .sort_values("score", ascending=False)
    )
    result = gp.prerank(
        rnk=rank,
        gene_sets=str(GMT),
        min_size=15,
        max_size=500,
        permutation_num=permutations,
        threads=4,
        seed=seed,
        weight=1.0,
        no_plot=True,
        outdir=None,
        verbose=False,
    )
    d = result.res2d.rename(
        columns={
            "Term": "term",
            "ES": "es",
            "NOM p-val": "nom_p",
            "FDR q-val": "fdr_q",
            "Lead_genes": "leading_genes",
            "Tag %": "tag",
        }
    )
    d = d[["term", "es", "NES", "nom_p", "fdr_q", "tag", "leading_genes"]].copy()
    check(len(d) == len(sets) and set(d.term) == set(sets), "Unexpected Hallmark eligibility")
    for key in ("es", "NES", "nom_p", "fdr_q"):
        d[key] = d[key].astype(float)
        check(np.isfinite(d[key]).all(), "Nonfinite enrichment output")
    check(d.fdr_q.between(0, 1).all() and d.nom_p.between(0, 1).all(), "Invalid GSEA probability")
    # Recalculate the original weighted statistic, independent of the GSEApy normalisation.
    genes = rank.gene.to_numpy(dtype=str)
    y = abs(rank.score.to_numpy())
    rows = []
    for term in d.term:
        hit = np.array([g in sets[term] for g in genes])
        pos = np.arange(len(y))
        trace = np.cumsum(np.where(hit, y / y[hit].sum(), -1.0 / (~hit).sum()))
        k = int(np.abs(trace).argmax())
        edge = genes[hit & (pos <= k)] if trace[k] > 0 else genes[hit & (pos > k)][::-1]
        rows.append((hit.sum(), trace[k], ";".join(edge)))
    d["overlap"] = [r[0] for r in rows]
    d["es_error"] = abs(d.es.to_numpy() - [r[1] for r in rows])
    d["leading_edge_match"] = d.leading_genes.to_numpy() == [r[2] for r in rows]
    d["tied_weights"] = len(y) - rank.score.nunique()
    return d.drop(columns="leading_genes")


def catalog(assoc, r, h):
    rows = []
    for i, (_, a) in enumerate(assoc.iterrows(), 1):
        m = a[MOLEC].idxmax()
        v = float(a[m])
        t = float(a.TSS)
        g = h[(h.factor == i) & (h.fdr_q < 0.05) & (h.NES.abs() >= 1.5)].copy()
        g["mag"] = abs(g.NES)
        if v >= 0.1 and v > t:
            cat = "biological"
        elif t >= 0.1 and t >= v:
            cat = "batch"
        elif len(g):
            cat = "program"
        else:
            cat = "residual"
        top = g.sort_values(["fdr_q", "mag"], ascending=[True, False]).iloc[0] if len(g) else None
        e, b = r[i - 1]
        rows.append(
            dict(
                factor=i,
                category=cat,
                molecular=m,
                adj_r2=v,
                TSS=t,
                expression=e,
                methylation=b,
                total=float(np.round(e + b, 5)),
                strongest_hallmark=None if top is None else top.term,
                NES=None if top is None else top.NES,
                fdr_q=None if top is None else top.fdr_q,
                hierarchy=["biological", "batch", "program", "residual"].index(cat),
                order=-v if cat == "biological" else -t if cat == "batch" else i,
            )
        )
    frame = pd.DataFrame(rows)
    total = frame.total.sum()
    ranked = frame.sort_values("total", ascending=False, kind="stable").copy()
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["fraction_of_factor_sum"] = np.round(ranked.total / total, 4)
    ranked["cumulative"] = np.round(ranked.total.cumsum() / total, 4)
    frame = frame.sort_values(["hierarchy", "order"])
    cells = []
    for x, k in enumerate(frame.factor, 1):
        a = assoc.iloc[k - 1]
        for y, key in enumerate(COVS, 1):
            v = float(a[key])
            cells.append(
                dict(
                    row=y,
                    column=x,
                    factor=k,
                    covariate=key,
                    adj_r2=v,
                    text=f"{v:.2f}" if v >= 0.05 else "",
                )
            )
    return frame, ranked, pd.DataFrame(cells)


def fig6(h):
    rows = []
    for j, k in enumerate(FIG6_FACTORS, 1):
        for row, term in enumerate(FIG6_TERMS, 1):
            val = h[(h.factor == k) & (h.term == term)].iloc[0]
            rows.append(
                dict(
                    row=row,
                    column=j,
                    factor=k,
                    term=term,
                    NES=val.NES,
                    fdr_q=val.fdr_q,
                    text=f"{val.NES:.1f}" if val.fdr_q < 0.05 else "",
                )
            )
    return pd.DataFrame(rows)


def run():
    import gseapy as gp

    check(
        sha(GMT) == "c9e2f2e9d2ceba31d8ece20ecd1df8c2c0515bd7a83517cf2aa3919659c29ff2",
        "Expected the 2024.1 human symbols Hallmark GMT",
    )
    c = Cohort()
    recs = manifest()
    ref, fits = reference(c, recs)
    f = fits[ref]
    z = f["z"]
    r = f["r"][f["idx"]]
    w = f["w"][0][:, f["idx"]]
    genes = c.features["expression"]
    names = set(genes)
    gs = {
        k: set(members)
        for k, _, *members in (line.rstrip().split("\t") for line in GMT.read_text().splitlines())
    }
    eligible = {term: gs[term] for term in gs if 15 <= len(names & gs[term]) <= 500}
    check(
        len(eligible) == len(gs) == 50 and set(FIG6_TERMS) <= eligible.keys(),
        "Unexpected gene sets",
    )
    panel = []
    for k, weights in enumerate(w.T, 1):
        check(np.ptp(weights) > 0, "No expression ranking")
        df = enrichment(gp, genes, weights, eligible, ref)
        df.insert(0, "factor", k)
        df.insert(0, "seed", ref)
        panel.append(df)
        print("Enrichment", k, "of", z.shape[1], flush=True)
    h = pd.concat(panel, ignore_index=True)
    check(
        len(h) == len(eligible) * z.shape[1] and not h.duplicated(["factor", "term"]).any(),
        "Incomplete GSEA",
    )
    assoc = c.score.factor_assoc(z, c.ann)
    cats, ranked, cells = catalog(assoc, r, h)
    fig6cells = fig6(h)
    active = h[h.fdr_q < 0.05]
    emt = np.array([g in gs[EMT] for g in genes])
    cos = unit(w).T @ unit(w)
    emt_cos = unit(w[emt]).T @ unit(w[emt])
    pearson = np.corrcoef(z.T)
    rows = []
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            rows.append(
                dict(
                    factor_a=i + 1,
                    factor_b=j + 1,
                    emt_cos=emt_cos[i, j],
                    all_cos=cos[i, j],
                    abs_emt_cos=abs(emt_cos[i, j]),
                    abs_all_cos=abs(cos[i, j]),
                    score_r=pearson[i, j],
                )
            )
    counts = (
        h.assign(hit=h.fdr_q < 0.05, strict=(h.fdr_q < 0.05) & (abs(h.NES) >= 1.5))
        .groupby("factor")
        .agg(hits=("hit", "sum"), strict_hits=("strict", "sum"), min_q=("fdr_q", "min"))
        .reset_index()
    )
    counts["expression_percent"] = r[:, 0] * 100
    counts["methylation_percent"] = r[:, 1] * 100
    counts["category"] = cats.set_index("factor").category.reindex(counts.factor).values
    info = dict(
        reference=ref,
        reference_sha=recs["cling", ref]["sha"],
        K=len(r),
        gmt_sha=sha(GMT),
        gseapy=gp.__version__,
        seed=ref,
        permutations=10000,
        n_terms=len(gs),
        n_eligible=len(eligible),
        tests=len(h),
        hits=len(active),
        emt_factors=sorted(active[active.term == EMT].factor.unique().tolist()),
        emt_overlap=int(emt.sum()),
        max_es_error=h.es_error.max(),
        edge_mismatches=int((~h.leading_edge_match).sum()),
        tied_rank_tests=int(h.tied_weights.gt(0).sum()),
        taxonomy=cats.category.value_counts().to_dict(),
        source_sha=c.src,
    )
    publish(
        "hallmark",
        dict(
            gsea=h,
            significant=active,
            summary_by_factor=counts,
            emt_contrasts=rows,
            taxonomy=cats,
            figure_C15=ranked,
            figure_3=cells,
            figure_6=fig6cells,
        ),
        info,
    )
    print(
        "GBM Hallmark summary",
        ref,
        info["tests"],
        info["hits"],
        info["max_es_error"],
        info["edge_mismatches"],
    )
    check(
        h.loc[h.tied_weights.eq(0), "es_error"].max() < 1e-10
        and h.loc[h.tied_weights.eq(0), "leading_edge_match"].all(),
        "Independent running-sum mismatch",
    )


def secondary(tag):
    """Repeat the secondary-axis GSEA with a fixed permutation seed and orientation."""
    import json

    import gseapy as gp

    check(
        0 <= tag <= 25, "Expected seeds 0 through 24 or 25 for the high-precision reference check"
    )
    c = Cohort()
    recs = manifest()
    base = json.loads((OUT / "hallmark/summary.json").read_text())
    ref = base["reference"]
    check(
        ref == 6
        and sha(GMT) == base["gmt_sha"]
        and base["reference_sha"] == recs["cling", ref]["sha"],
        "Reference or GMT changed",
    )
    n_perm = 10000 if tag < 25 else 100000
    seed = tag if tag < 25 else ref
    panel = pd.read_csv(OUT / "primary/by_seed.csv")
    axes = panel[panel.method == "cling"].set_index("seed")

    def get_axis(s):
        f = fit(c, recs["cling", s])
        i = int(axes.loc[s, "second_factor"]) - 1
        check(
            i >= 0
            and axes.loc[s, "second_program"]
            and axes.loc[s, "hash"] == recs["cling", s]["sha"],
            "No matched secondary axis",
        )
        return i, f["z"][:, i], f["w"][0][:, f["idx"][i]]

    _, rz, _ = get_axis(ref)
    idx, z, w = get_axis(seed)
    sign = 1.0 if np.corrcoef(rz, z)[0, 1] >= 0 else -1.0
    genes = c.features["expression"]
    gs = {
        k: set(members)
        for k, _, *members in (line.rstrip().split("\t") for line in GMT.read_text().splitlines())
    }
    result = enrichment(gp, genes, w * sign, gs, ref, n_perm)
    check(
        result.leading_edge_match.all() and result.es_error.max() < 1.0e-10,
        "Secondary enrichment running sum mismatch",
    )
    d = result[["term", "NES", "fdr_q", "es"]].copy()
    d["permutations"] = n_perm
    d["fit_seed"] = seed
    d["permutation_seed"] = ref
    d["second_factor"] = idx + 1
    d["orientation"] = sign
    save(f"supplemental/secondary-{tag}.csv", d)


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 1:
        run()
    else:
        secondary(int(sys.argv[1]))
