# Reproducing the CLING results

The workflow covers 19 tables, 24 figures and five analyses reported in the text. It uses saved measurements to rebuild results without training the models again.

## Setup and verification

In a fresh Python 3.12 environment, start at the repository root.

```sh
python -m pip install -c reproducibility/constraints.txt ".[testing,reproducibility]"
cd reproducibility
make check
```

| Command | Coverage | Inputs |
| --- | --- | --- |
| `make check` | 45 items | Bundled data and summaries |
| `make check-gbm` | Figures 5, C.17 and C.18 | [GBM fit and annotations](workflows/studies/gbm/README.md#regenerating-the-private-figures) |
| `make check-full` | All 48 items | Both input sets |

Run the first two commands separately if the GBM inputs must stay on another system. Use the same code revision for both. The outputs go to `output/`. To rebuild one item, run its target, for example `make Table_3` or `make Figure_2`.

## What the checks cover

- [Main](main/) and [supplementary](appendix/) scripts compare table entries at the published precision and check figures against reference artwork. Figure C.19 assembles three saved panels. The two diagrams (A.1 and C.14) and the study design (Table B.1) are outside the 48 items.
- [Text checks](text/) cover paired time ratios, GBM comparisons, factors 6 and 8, prior sensitivity and factor retention.
- [Simulations](workflows/studies/simulations/controlled/) use 7,200 primary attempts across 40 settings and 25 seeds. The recorded schedule also contains 600 additional ablations and 50 prior-sensitivity attempts, excluded from the primary summaries and tests.
- The [raw-data workflows](workflows/README.md) describe preprocessing, fitting, timing and evaluation. Hardware and software versions affect new measurements.

To replay the stopping decisions from separately saved checkpoint archives, run the following from this directory. The GBM validation split lacks full checkpoint histories and is excluded.

```sh
python checks/replay_controlled.py --pbmc "$PBMC_DIR" --real "$REAL_DIR" --sensitivity
```
