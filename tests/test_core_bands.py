"""``backend = "core"`` of sensitivities, bands and design: ``sim.bands``' reductions and forward sensitivities and the
design matrices (``sensitivity_matrix``, ``experiment_design``) give the numbers of the default backend, on invented
curves, a golden model and the synthetic run. Reductions to 1e-9 of the band's largest value, sensitivities and design
matrices to 1e-5 of the matrix's largest value."""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.sim import bands as B
from phoskintime.networkmodel.sim import conformance, core_runtime
from phoskintime.networkmodel.sim import run as sim_run
from tests import cov_analysis_helpers as H

pytest.importorskip("phoskintime_core")


def _close(a, b, rel: float):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
    finite = np.isfinite(a)
    assert np.array_equal(a[~finite], b[~finite], equal_nan=True)
    scale = max(float(np.abs(a[finite]).max(initial=0.0)), 1e-12)
    assert np.abs(a[finite] - b[finite]).max(initial=0.0) <= rel * scale


def test_the_percentile_band_is_numpys():
    y = np.random.default_rng(1).lognormal(size=(7, 9))
    y[0, 1] = np.nan
    y[1:, 2] = np.nan       # one finite member: no band
    y[3, 4] = np.inf        # ignored, not poisoning
    core_runtime.reset()
    a = B.percentile_band(y, level=0.8)
    assert core_runtime.record()["band"] == {"core": 0, "sbmlsim": 0, "fallback_reasons": []}
    b = B.percentile_band(y, level=0.8, backend="core")
    assert core_runtime.record()["band"] == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    for x, z in zip(a, b):
        _close(x, z, 1e-9)


@pytest.mark.parametrize("log_state", [True, False])
def test_the_delta_band_is_numpys(log_state):
    rng = np.random.default_rng(2)
    y = rng.lognormal(size=6)
    y[1] = -0.5             # the symmetric band where the curve is not positive
    y[2] = np.nan
    jac = rng.standard_normal((6, 3))
    jac[3, 0] = np.nan      # no sensitivity, no band
    root = rng.standard_normal((3, 3))
    cov = root @ root.T
    core_runtime.reset()
    a = B.delta_band(y, jac, cov, level=0.9, log_state=log_state)
    b = B.delta_band(y, jac, cov, level=0.9, log_state=log_state, backend="core")
    assert core_runtime.record()["band"] == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    for x, z in zip(a, b):
        _close(x, z, 1e-9)


def test_the_errors_of_the_bands_do_not_depend_on_the_backend():
    with pytest.raises(B.BandError, match="at least two curves"):
        B.percentile_band(np.ones((1, 3)), backend="core")
    with pytest.raises(B.BandError, match="does not match a curve"):
        B.delta_band(np.ones(3), np.ones((2, 1)), np.eye(1), backend="core")


def test_forward_sensitivities_are_sbmlsims():
    name = conformance.MODELS[0]
    path = conformance.GOLDEN / f"{name}.xml"
    model = sim.load(path)
    parameters = [f"ck_{model.kinases[0]}", f"A_{model.genes[0]}"]
    curves = sim_run.outputs(model)[:4]
    settings = {"end": 60.0, "steps": 12, "relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}
    core_runtime.reset()
    a = B.forward_sensitivities(path, curves, parameters, **settings)
    b = B.forward_sensitivities(path, curves, parameters, backend="core", **settings)
    assert core_runtime.record()["sensitivity"] == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    assert set(a) == set(b) == set(curves) and any(np.abs(a[c]).max() > 0 for c in curves)
    _close(np.stack([a[c] for c in curves]), np.stack([b[c] for c in curves]), 1e-5)


def test_an_unknown_parameter_is_sbmlsims_error_and_is_counted():
    path = conformance.GOLDEN / f"{conformance.MODELS[0]}.xml"
    core_runtime.reset()
    with pytest.raises(RuntimeError, match="no_such_curve"):  # sbmlsim's own error
        B.forward_sensitivities(path, ["no_such_curve"], ["no_such_parameter"], end=10.0, backend="core")
    record = core_runtime.record()["sensitivity"]
    assert record["core"] == 0 and record["sbmlsim"] == 1


@pytest.fixture(scope="module")
def problem():
    return H.synthetic_problem()


@pytest.fixture
def mode():
    with H.run_mode(H.synthetic_run()[0]) as P:
        yield P


def _both(problem, monkeypatch, fn):
    """``fn()`` on roadrunner and on the core, and the core's simulation record."""
    out = []
    for backend in ("sbmlsim", "core"):
        monkeypatch.setattr(problem.sys, "backend", backend, raising=False)
        core_runtime.reset()
        out.append(fn())
    return (*out, core_runtime.record()["simulation"])


def test_the_sensitivity_matrix_is_the_same(problem, mode, monkeypatch):
    from phoskintime.networkmodel.uncertainty import sensitivity_matrix as SM

    sigma = {"protein": 0.5, "mrna": 0.5, "phospho": 0.5}
    theta = np.asarray(problem.theta_start, float)
    a, b, used = _both(problem, monkeypatch, lambda: SM.sensitivity_matrix(problem, theta, sigma))
    assert used["core"] > 0 and used["sbmlsim"] == 0, used
    _close(a["y"], b["y"], 1e-6)
    _close(a["S"], b["S"], 1e-5)


def test_the_design_rows_and_their_derivatives_are_the_same(problem, mode, monkeypatch):
    from phoskintime.networkmodel.uncertainty import experiment_design as ED
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, free_mask

    theta = np.asarray(problem.theta_start, float)
    rows, grid, absolute = ED.extra_rows(problem, "D1")

    def both():
        f = ED.design_rows_function(problem, rows, grid, absolute=absolute)
        return f(theta), central_jacobian(f, theta, free_mask(problem))

    a, b, used = _both(problem, monkeypatch, both)
    assert used["core"] > 0 and used["sbmlsim"] == 0, used
    _close(a[0], b[0], 1e-6)
    _close(a[1], b[1], 1e-5)
