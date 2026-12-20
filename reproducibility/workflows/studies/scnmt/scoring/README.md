# scNMT-seq evaluation

After [fitting](../controlled), keep the same exported paths and `cling` environment. Run from this directory. The array scores seven embeddings per seed. Aggregation requires all 25 seeds and verifies file hashes, paired allocations and retained factors.

```bash
mkdir -p logs
scores=$(sbatch --parsable --array=0-24 evaluate.sbatch score)
sbatch --dependency=afterok:${scores%%;*} evaluate.sbatch aggregate
```

Alternatively, use one numerical thread on a compute host.

```bash
python -I -B evaluate.py score
python -I -B evaluate.py aggregate
```

- **Association** uses maximum adjusted R² across regressions of individual coordinates on each annotation.
- **Prediction** averages macro-F1 over five matched stratified folds using a 300-tree random forest on full-cohort embeddings. Fine cell-type prediction excludes classes below five cells, leaving 1,513 cells across 18 classes.
- **Integration** uses [scib-metrics](../../../analysis/single_cell.py) 0.5.9 in `cling-multigrate`. Five coarse cell types and 24 embryo labels define the targets. The overall score averages biological and batch means with weights 0.6 and 0.4.
- **Diagnostics** include the largest absolute off-diagonal correlation and loading stability by maximum absolute cosine matching to the maximum-ELBO fit. Ties or missing ELBOs across all fits use the lowest seed.

Continue with [table export](../benchmark_scores). Keep cell-level data in the run directory.

## Figure C.11

From `reproducibility/`, `make Figure_C11` redraws the panels from [stored coordinates](../embedding_umap/plot_data.json). To recompute UMAP from seed 0 for every method, submit from this scoring directory after aggregation.

```bash
cd ../embedding_umap
mkdir -p logs
sbatch figure.sbatch
```

On a compute host, use `python -I -B umap_figure.py` in `cling-multigrate` from `embedding_umap/`. UMAP uses Euclidean distances, 15 neighbours, minimum distance 0.1 and seed 42. Outputs go to `<run>/evaluation/figures`. Use `--check` with PyMuPDF and umap-learn 0.5.12 to compare with the reference, or `--export-plot-data PATH` to export fresh coordinates.
