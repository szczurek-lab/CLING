# CLING

[![CI](https://github.com/szczurek-lab/CLING/actions/workflows/ci.yml/badge.svg)](https://github.com/szczurek-lab/CLING/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)

**Cross-view Latent Integration via Nonparametric Gamma Shrinkage** is a Bayesian factor model for multi-view data. It learns shared sample scores, view-specific loadings and the number of active factors. It supports missing entries and does not require outcome labels.

## Installation

Install the current version with Python 3.9 or later and Git.

```sh
python -m pip install "git+https://github.com/szczurek-lab/CLING.git"
```

From a local checkout, run `python -m pip install .` or `python -m pip install ".[tutorial]"` for the [tutorial](tutorial/CLING_tutorial.ipynb).

## Fit a model

Supply one samples-by-features matrix per view. Align the sample order across views and use `NaN` for missing values.

```python
import numpy as np
import cling

rng = np.random.default_rng(42)
shared = rng.normal(size=(100, 3))
views = [shared @ rng.normal(size=(3, d)) + 0.3 * rng.normal(size=(100, d))
         for d in (80, 60)]
views[0][5, 3] = np.nan

model = cling.fit(views, view_names=["rna", "atac"], seed=42)
active = model.active_factor_mask()
scores = model.get_factors()[:, active]
loadings = [w[:, active] for w in model.get_weights()]
print(model.training.stop_reason, scores.shape)
```

## Key settings

| Option | Default for standard CLING fits |
| --- | --- |
| `K_init=30` | Fit 30 columns and keep all of them available after training. |
| `init_mode="pca"`, `seed=None` | Initialise by PCA. Pass an integer seed for repeatable initialisation. |
| `center=True`, `scale_views=False` | Centre each feature without rescaling its view. |
| `hp=None` | Use Gamma(3, 2.5) shrinkage increments through 1,000 samples and Gamma(3, 1) above 1,000, in shape–rate notation. |
| `convergence_mode="auto"`, `max_iter=None` | Check [stability](reproducibility/workflows/studies/pbmc/solver/README.md#stopping) every 250 sweeps, up to 48,000 sweeps. |
| `active_factor_mask(epsilon=0.01)` | Select factors explaining at least 1% of the variance in any view. |

Version 1.1.0 introduces stability checks for standard single-group fits. Use `model.training.history_iterations` to locate the recorded ELBO values and `model.training.stop_reason` to distinguish convergence from reaching the limit. The stopping rule and the prior at exactly 1,000 samples changed since 1.0.1, so results can differ. See [fit](src/cling/api.py) for other configurations.

## Reproduce the study

The [verification guide](reproducibility/README.md) covers 45 results using bundled inputs and three figures requiring the saved GBM fit and annotations. The [benchmark workflows](reproducibility/workflows/README.md#studies) link to the datasets, preprocessing and independent fits.

The code is distributed under the [MIT licence](LICENSE). The bundled Roboto fonts have a [separate licence](reproducibility/workflows/benchmarks/real_gbm/fonts/LICENSE.txt). See [CITATION.cff](CITATION.cff) for attribution.
