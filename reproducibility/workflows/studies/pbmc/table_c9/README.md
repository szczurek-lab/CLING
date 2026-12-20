# PBMC Multiome | Table C.9

To check the bundled results from this directory, run `python -I -B summarize.py --check` and `python -I -B aggregate.py selftest`. The first uses the standard library. The synthetic test also needs NumPy, SciPy and threadpoolctl.

## Prepare new fits

Follow the [environment setup](../../../README.md) and configure [paths.env](../../../../paths.env.example) with absolute paths and a new private `CLING_WORK`. Use the official MOJITOO checkout at `1ee6af174fc8ba31641f82baaec589ec6ebb4576` and R with Matrix, fda and corpcor. Set `CLING_RSCRIPT` if Rscript is outside PATH. Start in the repository root with `cling` active.

```bash
set -a
source reproducibility/paths.env
set +a
cd reproducibility/workflows
bash benchmarks/real_pbmc_multiome/00_download_pbmc_multiome.sh
python benchmarks/real_pbmc_multiome/01_prepare_pbmc_multiome.py
python benchmarks/real_pbmc_multiome/02_check_missingness.py
(
  cd benchmarks/real_pbmc_multiome
  Rscript annotation/annotate_pbmc_markers.R data/raw/filtered_feature_bc_matrix data/annotation/pbmc_marker_labels.tsv.gz
)
cd studies/pbmc/table_c9
```

Use Seurat 4.0.1 for the reference labels (30 PCs, seed 42, Louvain resolution 1.2, seed 0). The 23 clusters map to seven marker classes. Both assays have 12,012 aligned nuclei and 2,000 features. The 10x archive SHA-256 is `872b0dba467d972aa498812a857677ca7cf69050d4f9762b2cd4753b2be694a1`. For existing inputs set `CLING_PBMC_DATA` to the processed directory and `CLING_PBMC_LABELS` to the annotation TSV.

## Matched fitting times

Use a Bash shell and Linux Slurm nodes with CPU affinity support. List 25 distinct eligible nodes in `CLING_PBMC_NODE_FILE`, one per line in seed order. Set `CLING_PBMC_CPU` to the common CPU model substring (default `6248R`). Each allocation requests eight logical CPUs and runs all configurations sequentially on four physical cores of one socket.

```bash
umask 077
mkdir -p logs
mapfile -t nodes < "${CLING_PBMC_NODE_FILE:?}"
test "${#nodes[@]}" -eq 25 && test "$(printf '%s\n' "${nodes[@]}" | sort -u | wc -l)" -eq 25 || exit 1
fits=()
for seed in {0..24}; do
    id=$(sbatch --parsable --array="$seed" --nodelist="${nodes[$seed]}" run.sbatch) || exit 1
    fits+=("${id%%;*}")
done
deps=$(IFS=:; echo "${fits[*]}")
score=$(sbatch --parsable --dependency="afterok:$deps" --array=0-24 evaluate.sbatch score) || exit 1
sbatch --dependency="afterok:${score%%;*}" evaluate.sbatch aggregate
```

After aggregation, run `python -I -B summarize.py --check --directory "$CLING_WORK/pbmc_native/summary"`. The same fits support [enrichment](../enrichment) and [threshold sensitivity](../threshold_sensitivity). Keep fit files and logs private. If a method fails, archive that seed’s files and repeat its entire block.

The [PBMC solver](../solver) uses Gamma(3, 1) global increments. Multigrate uses widths 16 and 12. The [configuration file](../../../benchmarks/real_pbmc_multiome/configs/methods.yaml) supplies MOFA, MuVI and PCA options. CLING starts with 30 factors and checks stability every 250 sweeps up to 48,000. The four linear methods retain factors explaining at least 1% in any view, with a minimum of one. MOJITOO uses 30 PCs per view and BH at 0.05.

Timing runs from model setup on prepared inputs through coordinate extraction. It includes selection, Multigrate data organization and MOJITOO PCA, transfer and R startup. Shared loading and downstream scoring are excluded. Worker and child RSS is sampled every ~50 ms. Brief peaks can be missed and shared pages counted twice. Summaries give means ± sample SD and median within-seed time ratios relative to CLING.

## Table definitions

K is the median retained dimension. Redundancy averages absolute off-diagonal correlations. Match stability pools absolute matched correlations across 300 seed pairs. Neighbourhood stability divides the shared-neighbour total by 300 × 12,012 × 15, excluding each query nucleus.

The [scorer](../../../analysis/single_cell.py) uses unweighted native embeddings with scib-metrics 0.5.9. Its Euclidean lists include the query (15 entries for Leiden and graph connectivity, 90 for cLISI). Leiden resolution uses the marker labels and seed 42. Maximum adjusted R² uses one regression per coordinate on cell type.
