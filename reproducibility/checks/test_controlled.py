"""Small synthetic records exercise the aggregate replay without private archives."""

import pytest

from replay_controlled import replay


def stable_record():
    log, trace = [], []
    for sweep in range(250, 4001, 250):
        movement = {
            "valid": True, "same_raw": True, "entered": [], "exited": [],
            "Z_min": 1.0, "W_min": 1.0, "full_drift": 0.0, "retained_drift": 0.0,
        }
        decision = {2000: False, 4000: True}.get(sweep)
        log.append([sweep, -10.0, decision])
        trace.append({"t": sweep, "kept": [1], "r": [0.009, 0.01],
                      "d": movement if sweep > 250 else None})
    return {"n_iterations": 4000, "quick": 4000, "standard": None, "reason": "early_exit",
            "initial": -11.0, "final_elbo": -10.0, "log": log, "trace": trace}


def test_inclusive_variance_threshold_and_first_eligible_block():
    assert replay(stable_record(), 100, 2, 48000) == [1]


@pytest.mark.parametrize("key, value, error", [
    ("n_iterations", 50000, "limit"),
    ("n_iterations", 3750, "incomplete"),
    ("final_elbo", -10.1, "final ELBO"),
    ("quick", 2000, "recorded stop"),
    ("reason", "cap", "stopping reason"),
])
def test_bad_endpoint(key, value, error):
    solver = stable_record()
    solver[key] = value
    with pytest.raises(ValueError, match=error):
        replay(solver, 100, 2, 48000)


def test_same_count_different_mask():
    solver = stable_record()
    solver["trace"][5].update(kept=[0], r=[0.01, 0.009])
    with pytest.raises(ValueError, match="mask transition"):
        replay(solver, 100, 2, 48000)


def test_unchanged_elbo_with_unstable_factors():
    solver = stable_record()
    solver["trace"][-1]["d"]["Z_min"] = 0.99
    with pytest.raises(ValueError, match="block decision"):
        replay(solver, 100, 2, 48000)


def test_continued_after_first_pass():
    solver = stable_record()
    solver["n_iterations"] += 250
    solver["trace"].append(dict(solver["trace"][-1], t=4250))
    solver["log"].append([4250, -10.0, None])
    with pytest.raises(ValueError, match="continued past"):
        replay(solver, 100, 2, 48000)


def test_benchmark_adapter_distinguishes_sweeps_and_checkpoints(monkeypatch):
    from pathlib import Path

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from workflows.benchmarks.common.methods.cling import ClingAdapter

    rng = np.random.default_rng(128)
    data = {"v1": rng.normal(size=(40, 4)), "v2": rng.normal(size=(40, 6))}
    adapter = ClingAdapter("cling")
    previous = adapter.fit(data, 3, {"max_iter": 5}, 7)
    assert previous.hparams["resolved_convergence"]["convergence_mode"] == "slow"
    assert len(previous.elbo_history) == previous.n_iterations == 5

    controls = {"max_iter": 301, "convergence_mode": "stability"}
    fit = adapter.fit(data, 3, controls, 7)
    details = fit.hparams["resolved_convergence"]
    assert details["engine"] == "gram" and details["stop_reason"] == "cap"
    assert details["history_iterations"] == [250, 301]
    assert len(fit.elbo_history) == 2 and fit.n_iterations == 301
    assert not fit.converged
