"""Check the frozen grid, toy CAVI fits and a separate PCA worker without optional packages."""
from __future__ import annotations

# ruff: noqa: E402  set numerical thread limits before imports

import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run

run.configure()

import numpy as np
from scipy.special import digamma, gammaln

import design
import solver
from solver import cling
from cling.inference.vi_loop import resolved_options
from worker import select


def _gamma(a, b, shape, rate, scale=1., logscale=0.):
    """E[X], E[log X], E[log p(X)]+H[q(X)] under Gamma(shape, rate*scale)."""
    ex = a/b
    elog = digamma(a) - np.log(b)
    prior = shape*(np.log(rate)+logscale) - gammaln(shape) + (shape-1)*elog - rate*scale*ex
    entropy = a - np.log(b) + gammaln(a) + (1.-a)*digamma(a)
    return ex, elog, np.sum(prior + entropy)


def _elbo(m, method, rate, local):
    """Check all terms directly from variational parameters, bypassing node ELBOs."""
    z, vz = m.factors.vi_mu, m.factors.vi_var
    value = 0.5*np.sum(1 + np.log(vz) - z*z - vz)
    for i, obs in enumerate(m.observations):
        w, vw = m.loadings[i].vi_mu, m.loadings[i].vi_var
        delta = m.delta if method == 'cling_ard' else m.delta[i]
        ed, ld, term = _gamma(delta.vi_a, delta.vi_b, 3., rate)
        if method != 'cling_ard' or i == 0:  # ARD shares one global chain across views
            value += term
        ephi, lphi = 1., 0.
        if method == 'cling':
            p = m.phi[i]
            ephi, lphi, term = _gamma(p.vi_a_phi, p.vi_b_phi, .5, 1.)
            value += term
        alpha = m.alpha[i]
        ea, la, term = _gamma(alpha.vi_a, alpha.vi_b, local, local, ephi, lphi)
        value += term
        value += .5*np.sum(1 + np.log(vw) + la + np.cumsum(ld)
                            - (w*w + vw)*ea*np.cumprod(ed))
        tau = m.tau[i]
        et, lt, term = _gamma(tau.vi_a, tau.vi_b, .001, .001)
        value += term
        error = (obs.Y - z @ w.T)**2 + (z*z) @ vw.T + vz @ (w*w + vw).T
        value += .5*np.sum(lt - np.log(2*np.pi) - et*error)
    return float(value)


def _r2(views, z, w):
    """Direct single-column residual norms with the archived centering."""
    out = []
    for key in sorted(views):
        y = views[key] - views[key].mean(axis=0)
        ss = np.sum(y*y)
        gains = [ss - np.sum((y - np.outer(x, v))**2) for x, v in zip(z.T, w[key].T)]
        out.append(np.asarray(gains)/(ss + 1.e-12))
    return np.clip(np.array(out).T, 0., 1.)


def check_run(method, rate, local):
    rng = np.random.default_rng(42)
    views = {k: rng.normal(size=(48, d)) + 1.5 for k, d in [('z',25), ('a',32), ('p',16)]}
    label = "cling_large" if method == "cling" and rate == 1 else method
    hp = design.MODELS[label]
    seed = 16
    priors = cling.CLINGHyperparameters(
        shrinkage=cling.ShrinkageHyperparameters(3., rate, 3., rate),
        precision=cling.LocalPrecisionHyperparameters(local, local))
    names = sorted(views)
    ref = cling.build([views[k] for k in names], K_init=30, variant=method, hp=priors,
                      init_mode='pca', center=True, scale_views=False, seed=seed)
    assert type(ref) is solver.METHODS[method]
    auto = resolved_options(ref, cling.TrainingOptions())
    assert auto.convergence_mode == ('stability' if method == 'cling' else 'slow')
    assert solver.CAP == 48000
    explicit = resolved_options(ref, cling.TrainingOptions(convergence_mode='stability'))
    assert explicit.max_iter == solver.CAP and explicit.prune_threshold is None
    with patch.object(solver, 'CAP', 500):
        result = solver.run(views, seed, method, hp)
    z, w, scores, info = (result[k] for k in ('Z','W','r2','info'))
    json.dumps(info, allow_nan=False)
    assert (not info['converged'] and info['stop_reason'] == 'cap'
            and info['n_iterations'] == 500 and info['view_names'] == names)
    assert z.shape == (48, 30) and scores.shape == (30,3)
    assert all(w[k].shape == (views[k].shape[1],30) for k in names)
    assert info['engine'] == 'complete' and info['check_interval'] == 250
    for noise in ref.tau:
        noise.refresh_residual()
    logs = info['stability']
    np.testing.assert_allclose(logs['initial'], ref.compute_elbo(), rtol=2.e-13)
    assert [r[0] for r in logs['log']] == [250,500]
    for i in range(2):
        for _ in range(250):
            ref.update_step()  # Standard, unaccelerated CAVI
        val = ref.compute_elbo()
        manual = _elbo(ref, method, rate, local)
        # Exact Gamma formula above omits the package's tiny log-rate guards.
        np.testing.assert_allclose(manual, val, atol=1e-6, rtol=1e-11)
        np.testing.assert_allclose(logs['log'][i][1], val, atol=1e-8, rtol=1e-11)
        raw_scores = _r2(views, ref.get_factors(), dict(zip(names, ref.get_weights())))
        np.testing.assert_allclose(logs['trace'][i]['r'], raw_scores.max(1), atol=1e-10, rtol=1e-10)
        keep = np.flatnonzero(raw_scores.max(1) >= .01).tolist()
        assert keep == logs['trace'][i]['kept']
    np.testing.assert_allclose(z, ref.get_factors(), rtol=1e-9, atol=1e-9)
    for k, v in zip(names, ref.get_weights()):
        np.testing.assert_allclose(w[k], v, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(scores, raw_scores, atol=1e-10, rtol=1e-10)
    assert info['K_raw'] == len(keep) and info['K_reported'] == max(1,len(keep))
    assert info['fallback'] == (not keep)
    if not keep:
        assert not logs['trace'][-1]['d']['valid']
    print(f"{method} b={rate:g}: raw K={len(keep)}, max |dZ|={np.max(abs(z-ref.get_factors())):.3g}, "
          f"max |dR2|={np.max(abs(scores-raw_scores)):.3g}, "
          f"|dELBO|={abs(info['final_elbo']-val):.3g}, |manual-ref|={abs(manual-val):.3g}")


def check_schedule(cases):
    with (design.HERE.parent / "attempts.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == run.FIELDS
        rows = list(reader)
    expected = {(c["block"], m) for c in cases.values() for m in c["order"]}
    assert len(rows) == len(expected) == 7850
    for r in rows:
        c = cases[r["block"]]
        m = r["method"]
        expected.remove((c["block"], m))
        assert c["order"][int(r["position"])] == m
        assert all(r[k] == str(c[k]) for k in ("seed", "condition", "family", "setting", "N",
                                                "true_K", "sweep", "value"))
        assert r["role"] == design.role(c["family"], m)
        hp = design.parameters(c, m)
        if m in ("cling", "cling_mild"):
            rate = 1 if c["N"] > 1000 and m == "cling" else 2.5
            assert hp["priors"]["shrinkage"]["b1"] == rate
        if m == "multigrate":
            assert (hp["train_size"] == 1) == (c["family"] == "MOFA generator")
    assert not expected
    # Exercise all five generators and compare the rounded fingerprints.
    for block in ("B01-00", "B13-00", "B31-00", "B36-00", "B37-00"):
        design.generate(cases[block])


def check_selection():
    r2 = np.zeros((30, 3))
    r2[7, 2] = .009
    out = dict(Z=np.eye(30), r2=r2)
    _, raw, keep = select(out, "mofa")
    assert not raw.any() and np.flatnonzero(keep).tolist() == [7]
    r2[8, 1] = .01
    _, raw, keep = select(out, "cling")
    assert np.array_equal(raw, keep) and np.flatnonzero(keep).tolist() == [8]
    out["r2"] = None
    assert select(out, "multigrate")[2].all()


def check_worker(cases):
    # An isolated smoke test using only 39 features across the three views.
    from common.simulators import simulate_linear_sparse
    case = cases["B13-00"]
    toy = simulate_linear_sparse(**dict(case["kwargs"], D=[12, 13, 14]), seed=0)
    views = toy.data
    truth = dict(Z=toy.Z, sparsity=np.asarray(toy.config["sparsity"]))
    for i, key in enumerate(design.VIEWS):
        truth["W_" + key] = toy.W[i]
        truth["support_" + key] = toy.support_masks[i]
    hashes = {k: design.digest(v) for k, v in dict(views, Z=toy.Z).items()}
    test_case = dict(case, hashes=hashes)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch.object(run, "generate", return_value=(views, truth, hashes)):
            run.run(test_case, root, ["pca"], unbound=True, exact=True)
        run.collect({case["block"]: test_case}, root, partial=True)
        with (root / "partial-attempts.csv").open(newline="") as stream:
            row, = csv.DictReader(stream)
        assert row["method"] == "pca" and row["status"] == "returned"
        assert int(row["matched_pairs"]) == min(5, int(row["K_retained"]))
        assert 0 <= float(row["loading_jaccard"]) <= 1
        assert float(row["fit_seconds"]) > 0 and not row["peak_MiB"]
        # The scorer must reject a modified truth file before recomputing metrics.
        data = root / "data"
        truth["Z"][0, 0] += 1
        np.savez(data / "B13-00.truth.npz", **truth)
        try:
            run.score_all(test_case, data, root / "runs" / test_case["block"], ["pca"])
        except ValueError as exc:
            assert "changed after generation" in str(exc)
        else:
            raise AssertionError("Tampered truth passed the integrity check")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run selftest without -O")
    cases = design.schedule()
    check_schedule(cases)
    check_selection()
    check_worker(cases)
    for args in [("cling", 2.5, .1), ("cling", 1., .1), ("cling_mgp", 1., 1.5),
                 ("cling_ard", 2.5, .1)]:
        check_run(*args)
    print("Verified 7,850 scheduled attempts, five generators, the PCA worker and four toy fits.")
