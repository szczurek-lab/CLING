# Evo-Devo | Table 1, Tables C.4–C.6 and Figures C.7–C.10

Follow the [environment setup](../../../README.md) and configure [paths.env](../../../../paths.env.example) with absolute paths and a new private `CLING_WORK`. Use the official MOJITOO checkout at `1ee6af174fc8ba31641f82baaec589ec6ebb4576` and R with Matrix, fda and corpcor. Set `CLING_RSCRIPT` if Rscript is outside PATH. Start in the repository root with `cling` active.

```bash
set -a
source reproducibility/paths.env
set +a
cd reproducibility/workflows
bash benchmarks/real_evo_devo/00_download_evodevo.sh
python benchmarks/real_evo_devo/01_prepare_evodevo.py
cd studies/evo_devo/controlled
```

The five organ views share 83 species–stage samples. Each uses 500 genes selected by variance after filtering at 20% missingness, followed by median imputation and standardization. Species and stage enter only the evaluation. For existing inputs set `EVO_DATA` to the processed directory.

## Matched fitting times

Use a Bash shell and Linux Slurm nodes with CPU affinity support. List 25 distinct eligible nodes in `EVO_NODE_FILE`, one per line in seed order. Set `EVO_CPU` to the common CPU model substring (default `6248R`). Each allocation requests eight logical CPUs and runs all configurations sequentially on four physical cores of one socket.

```bash
umask 077
mkdir -p logs
mapfile -t nodes < "${EVO_NODE_FILE:?}"
test "${#nodes[@]}" -eq 25 && test "$(printf '%s\n' "${nodes[@]}" | sort -u | wc -l)" -eq 25 || exit 1
for seed in {0..24}; do
    sbatch --array="$seed" --nodelist="${nodes[$seed]}" fit.sbatch || exit 1
done
```

After all jobs finish, run `python -I -B collect.py` to verify the blocks and save `manifest.csv`. Continue with [scoring](../benchmark_scores). The default `EVO_RUN` is `$CLING_WORK/evo_native`. Keep fit files and logs private. If a method fails, archive that seed’s files and repeat its entire block.

[Settings](../../../benchmarks/real_evo_devo/configs/methods.yaml) use Gamma(3, 2.5) global increments for CLING and Multigrate widths 16 and 25. An additional width of 26 preserves the original schedule and is excluded from all paper comparisons. CLING starts with 30 factors and checks stability every 250 sweeps up to 48,000. The four linear methods retain factors explaining at least 1% in any view, with a minimum of one. MOJITOO uses 30 PCs per view and BH at 0.05.

Timing runs from model setup on prepared inputs through coordinate extraction. It includes selection, Multigrate data organization and MOJITOO PCA, transfer and R startup. Shared loading and downstream scoring are excluded. Worker and child RSS is sampled every ~5 ms. Brief peaks can be missed and shared pages counted twice. Summaries give means ± sample SD and median within-seed time ratios relative to CLING.
