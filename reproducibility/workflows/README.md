# Benchmark workflows

To regenerate the manuscript from saved results, use the [verification guide](../README.md). For independent fits, follow the study guides below.

## Setup

Start in `reproducibility/workflows/`. Create the [environments](../environments/) for the methods you plan to run. Set absolute paths in a local copy of [paths.env.example](../paths.env.example). Choose an empty working directory outside the checkout for run files.

```sh
for env in cling muvi multigrate sofa
do
    conda env create -f "../environments/$env.yml"
done
cp ../paths.env.example ../paths.env
# Edit ../paths.env before continuing.
set -a
source ../paths.env
set +a
```

MOJITOO uses R with Matrix, fda and corpcor. Clone the official implementation at the revision checked by the workflow.

```sh
git clone https://github.com/CostaLab/MOJITOO.git "$MOJITOO_UPSTREAM"
git -C "$MOJITOO_UPSTREAM" checkout 1ee6af174fc8ba31641f82baaec589ec6ebb4576
```

For PBMC annotation, install Seurat in R. The PBMC enrichment analysis uses the Enrichr Hallmark library. Run the following in the CLING environment. For GBM, obtain the human Hallmark file h.all.v2024.1.Hs.symbols.gmt from MSigDB.

    python -c "import gseapy; gseapy.get_library('MSigDB_Hallmark_2020', save='Enrichr.MSigDB_Hallmark_2020.gmt')"

## Studies

| Study and source data | Preparation and fitting | Evaluation |
| --- | --- | --- |
| Simulations | [Generators and matched runs](studies/simulations/controlled/refit/) | [Recovery, paired tests and resource use](studies/simulations/controlled/) |
| [Evo-Devo](https://figshare.com/articles/dataset/MEFISTO_Data_for_tutorials/13233860) | [Organ expression](studies/evo_devo/controlled/) | [Prediction and factor associations](studies/evo_devo/benchmark_scores/) |
| [scNMT-seq](https://figshare.com/articles/dataset/MEFISTO_Data_for_tutorials/13233860) | [Mouse gastrulation](studies/scnmt/controlled/) | [Integration](studies/scnmt/scoring/) and [benchmark tables](studies/scnmt/benchmark_scores/) |
| [PBMC](https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-no-cell-sorting-10-k-1-standard-2-0-0) | [10x Multiome](studies/pbmc/table_c9/) | [RNA enrichment](studies/pbmc/enrichment/) and [threshold sensitivity](studies/pbmc/threshold_sensitivity/) |
| [GBM](https://www.cbioportal.org/study/summary?id=gbm_tcga) | [TCGA preparation, fitting and validation](studies/gbm/controlled/) | [Summary export and figures](studies/gbm/) |

The study scripts pair methods within each seed on the same cores. Report mean fitting time and sample standard deviation across seeds. For speed comparisons, take the median of the within-seed time ratios. Keep individual records and fitted coordinates in the analysis environment.

## CLING settings

Standard CLING starts with 30 factors, uses PCA initialisation and monitors [stability](studies/pbmc/solver/README.md#stopping) every 250 sweeps up to 48,000. Gamma distributions use shape and rate. The global increments use Gamma(3, 2.5) up to 1,000 samples and Gamma(3, 1) above that. Each loading has its own φ drawn from Gamma(0.5, 1) and precision α conditional on φ drawn from Gamma(0.1, 0.1φ).

For the ablations, use the [explicit study settings](studies/simulations/controlled/refit/models.json) and `convergence_mode="stability"`. The general API defaults differ. CLING-MGP uses Gamma(1.5, 1.5) local precisions and Gamma(3, 1) global increments per view. CLING-ARD uses a Gamma(0.1, 0.1) precision per factor and view with shared Gamma(3, 2.5) increments.
