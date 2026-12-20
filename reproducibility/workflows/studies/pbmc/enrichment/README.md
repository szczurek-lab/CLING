# PBMC RNA loading enrichment | Figure C.12

Run from this directory in the manuscript environment.

```bash
python enrich.py verify
python plot_enrichment.py --results results --figure Figure_C12.pdf
```

The check reproduces the maximum-ELBO selection (seed 3) and significance summaries from 13,020 factor–gene set tests. The plot displays eight immune Hallmark sets and the two factors with significant hits among those sets. Factor 12 qualifies through ATAC and explains only 0.0033% of RNA variance. Enrichment concerns its RNA loading ranks.

## New evaluation

Complete [all 25 fits](../table_c9) and load `paths.env`. Use GSEApy 1.2.1 and the Enrichr `MSigDB_Hallmark_2020` library (SHA-256 `c5d03bcbc8fb76555847d96471a4c005ba8ffaaa63ef831c43a91419ce6fbed8`). The filter keeps 31 sets overlapping 15–500 genes each.

```bash
export GMT=/absolute/path/to/Enrichr.MSigDB_Hallmark_2020.gmt
job=$(sbatch --parsable --array=0-45 enrich.sbatch)
sbatch --dependency=afterok:"${job%%;*}" enrich.sbatch collect
```

Alternatively run `python enrich.py task INDEX` for indices 0–45, then `python enrich.py collect` on a compute host with one BLAS thread and two GSEApy threads. Pass `$CLING_WORK/pbmc_native/enrichment/results` to `enrich.py verify --results` or `plot_enrichment.py --results`.

- Tasks 0–24 align signed loadings by maximum absolute cosine assignment. Each fit uses 10,000 permutations with seed 0 and weight 1. GSEApy estimates FDR per factor (q < 0.05).
- Tasks 25–33 use permutation seeds 1–9 on the reference fit.
- Tasks 34–45 use 100,000 permutations and seed 0 on each reference factor.
