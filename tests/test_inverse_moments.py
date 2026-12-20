import numpy as np
import pytest

import cling
from cling.nodes import Delta, DeltaGlobal
from cling.utils import gamma_inverse_moment


def test_gamma_inverse_moment_at_boundary():
    shape = np.array([0.6, 1.0, 1.0 + 2.0**-20, 3.0])
    rate = np.array([0.1, 1.0, 2.0, 5.0])
    with np.errstate(divide="raise", invalid="raise"):
        inverse = gamma_inverse_moment(shape, rate)
    np.testing.assert_array_equal(inverse, [np.inf, np.inf, 2.0**21, 2.5])


def test_default_local_inverse_moments_diverge_but_elbo_is_finite():
    rng = np.random.default_rng(42)
    model = cling.build([rng.normal(size=(20, d)) for d in (6, 8)], K_init=3, seed=0)
    model.update_step()
    for alpha, phi in zip(model.alpha, model.phi):
        assert np.isposinf(alpha.E_inv_alpha).all()
        assert np.isposinf(phi.E_inv_phi).all()
    assert np.isfinite(model.compute_elbo())


@pytest.mark.parametrize("node", [Delta, DeltaGlobal])
def test_inverse_global_precision_after_divergent_increment(node):
    kwargs = {"m": 0} if node is Delta else {}
    delta = node(3.0, 1.0, 1.0, 1.0, N=20, K=3, M=1, D=[6], **kwargs)
    np.testing.assert_array_equal(delta.E_inv_delta, [0.5, np.inf, np.inf])
    np.testing.assert_allclose(delta.E_inv_gamma, [0.5, np.inf, np.inf])
    np.testing.assert_allclose(delta.E_gamma, [3.0, 3.0, 3.0])
