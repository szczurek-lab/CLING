"""Verify matching prior draws and the shared scale in Figure A.2."""

from pathlib import Path

import numpy as np


def test_paired_shrinkage_draws(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "workflows/studies/model/shrinkage_illustration"
    monkeypatch.syspath_prepend(str(folder))
    from cling_shrinkage_figs import RATES, SEED, draw
    from make_figure_a2 import NORM

    assert SEED == 2
    strong, w_strong = draw(RATES["strong"])
    mild, w_mild = draw(RATES["mild"])
    ratio = 2.5 ** np.arange(1, 31)
    np.testing.assert_allclose(strong, mild * ratio, rtol=2e-14)
    np.testing.assert_allclose(w_strong, w_mild / np.sqrt(ratio), rtol=2e-14)
    for w in (w_strong, w_mild):
        assert w.shape == (2, 15, 30)
        scaled = NORM(w.ravel())
        assert 0 < scaled.min() < scaled.max() < 1

    ticks = [-100, -10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100]
    np.testing.assert_allclose(NORM(ticks), np.linspace(0, 1, len(ticks)))
