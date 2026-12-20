"""Check the complete-data sweep against the mask-aware coordinate equations."""
import numpy as np
import pytest

import cling


@pytest.mark.parametrize("variant", ["CLING", "cling_pooling", "CLING-ARD", "CLING-MGP"])
@pytest.mark.parametrize("ard_factors", [False, True])
def test_complete_and_masked_kernels_agree(variant, ard_factors):
    rng = np.random.default_rng(27)
    data = [rng.normal(size=(24, d)) for d in (12, 9)]
    opts = dict(variant=variant, K_init=6, seed=7, ard_factors=ard_factors)
    complete = cling.build(data, **opts)
    reference = cling.build(data, **opts)
    reference._complete_single_group = False
    for sweep in range(5):
        if sweep == 3:
            keep = np.array([True, False, True, True, False, True])
            for model in (complete, reference):
                model.prune(keep)
        complete.update_step()
        reference.update_step()
        np.testing.assert_allclose(complete.get_factors(), reference.get_factors(), atol=1e-11)
        np.testing.assert_allclose(complete.factors.E_z_squared, reference.factors.E_z_squared, atol=1e-11)
        np.testing.assert_allclose(complete.compute_elbo(), reference.compute_elbo(), rtol=1e-12)
        for a, b in zip(complete.loadings, reference.loadings):
            np.testing.assert_allclose(a.E_w, b.E_w, atol=1e-11)
            np.testing.assert_allclose(a.E_w_squared, b.E_w_squared, atol=1e-11)
            np.testing.assert_allclose(a.observations.residual_mean, b.observations.residual_mean, atol=1e-11)
