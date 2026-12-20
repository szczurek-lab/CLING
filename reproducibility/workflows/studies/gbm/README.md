# GBM analysis

The [controlled workflow](controlled/) compares CLING, MOFA, MuVI, PCA and SOFA
on the same 25 seeds. SOFA uses G-CIMP as its only guide. All methods use
the same single-factor score, the largest adjusted R² among retained factors.

- Tables 3 and C.10–C.12 use the 125 full-cohort fits. Table C.12 adjusts
  24 paired tests across the unsupervised methods. Table C.11 uses mean
  fitting time and peak resident memory with sample SDs. Time ratios are
  medians of the 25 paired ratios.
- The [factor catalog](../../benchmarks/real_gbm/results/summary/catalog/)
  links the highest-ELBO CLING fit to its figures and Table C.13.
  Run `python factor_taxonomy.py` here to draw the classification diagram for
  Figure C.14, which is separate from the 48 benchmark items.
- Table C.14 and the retention analysis in Table D.17 use patient-disjoint
  validation. Appendix D.3 compares priors and ceilings on ten matched
  full-cohort seeds.
- Table C.15 measures G-CIMP agreement for 275 of 278 patients. The
  survival analysis refits the mixture among 276 patients with follow-up.
  The observed-label comparison uses 274 patients with both measurements.

## Regenerating the exports

Once all analyses finish, export the aggregate results into a new directory
from here. Review the generated `workflows/` tree before replacing any files.

```sh
python export_controlled.py "$GBM_RUN" "$CLING_WORK/gbm_export"
```

## Regenerating the private figures

Set `GBM_RUN` to the directory containing `gbm/manifest.csv` and `GBM_DATA`
to the directory containing `covariates.tsv` and `labels.tsv`. Keep these
files and all patient-level fits outside the checkout. Run this command
from the repository root in the rendering environment.

```sh
make -C reproducibility check-gbm
```

The check verifies the seed-6 fit against the manifest and compares
Figures 5, C.17 and C.18 with the reference artwork. The standard
`make check` uses only bundled inputs, including the panels for Figure C.19.
