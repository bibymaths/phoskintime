"""The run option ``backend = "core"`` (sim.core_runtime): plain simulation in phoskintime-core, checked against
roadrunner on invented systems; libroadrunner stays the reference and the default.

Trajectories: both at rtol = atol = 1e-10, difference <= 1e-6 of the scenario's largest value (at most 1e-6 absolute
where that value is below 1). Refused models and calls return roadrunner's array bit for bit and log the reason.
Tests that need the core are skipped (not run) without the optional package.
"""
import importlib.util
import logging
import sys as _pysys

import numpy as np
import pytest

from tests.small_systems import _make_sys, _random_params

HAS_CORE = importlib.util.find_spec("phoskintime_core") is not None
needs_core = pytest.mark.skipif(not HAS_CORE, reason="phoskintime_core (optional) is not installed")

FAMILIES = pytest.mark.parametrize("model_id", [0, 1, 2, 4],
                                   ids=["distributive", "sequential", "combinatorial", "saturation"])
TIMES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 7.5, 8.0, 16.0, 30.0])
TOL = dict(rtol=1e-10, atol=1e-10, max_steps=200000)


@pytest.fixture(autouse=True)
def _counts():
    from phoskintime.networkmodel.sim import core_runtime

    core_runtime.reset()
    yield
    core_runtime.reset()


def _small(model_id, seed=7):
    """An invented System of one family (tests/small_systems.py), initial state all ones."""
    from phoskintime.networkmodel.sim.simulate_sbml import PARAM_KEYS, SbmlModel

    rng = np.random.default_rng(seed + model_id)
    sys_ = _make_sys(model_id, rng)
    idx = sys_.idx
    idx.sites = [[f"S{j}" for j in range(int(n))] for n in idx.n_sites]
    idx.proxy_map = {}
    par = _random_params(sys_, rng)
    par["tf_scale"] = 0.8
    for k in PARAM_KEYS:
        setattr(sys_, k, np.atleast_1d(np.asarray(par[k], float)) if k != "tf_scale" else float(par[k]))
    sys_.data_y0 = lambda: np.ones(idx.state_dim)
    sys_.y0 = sys_.data_y0
    return sys_, SbmlModel(sys_, model_id)


def _both(sm, sys_, times=TIMES, y0=None):
    """(roadrunner's, the core's) trajectory of the System's current parameters."""
    sys_.backend = "sbmlsim"
    rr = sm.simulate(sys_, times, y0=y0, **TOL)
    sys_.backend = "core"
    core = sm.simulate(sys_, times, y0=y0, **TOL)
    return rr, core


def _assert_close(a, b):
    assert a.shape == b.shape
    assert np.max(np.abs(a - b)) <= 1e-6 * np.max(np.abs(a))


def _used():
    from phoskintime.networkmodel.sim import core_runtime

    return core_runtime.record()["simulation"]


def test_the_option_is_opt_in():
    from phoskintime.networkmodel.run.options import BY_KEY

    opt = BY_KEY["backend"]
    assert opt.default == "sbmlsim" and opt.choices == ("sbmlsim", "core") and opt.assumed_for_old_runs() == "sbmlsim"


def test_without_the_option_the_trajectory_is_roadrunners_bit_for_bit():
    sys_, sm = _small(0)
    got = sm.simulate(sys_, TIMES, **TOL)
    sm.start(sys_, float(TIMES[0]), sys_.y0())
    sm.rr.integrator.relative_tolerance = sm.rr.integrator.absolute_tolerance = 1e-10
    sm.rr.timeCourseSelections = ["time"] + sm.state_map
    ref = np.asarray(sm.rr.simulate(times=[float(t) for t in TIMES]), float)[:, 1:]
    assert np.array_equal(got, ref)
    assert sm._core is None and _used()["core"] == 0


@needs_core
@FAMILIES
def test_the_core_reproduces_roadrunner(model_id):
    sys_, sm = _small(model_id)
    y0 = np.random.default_rng(1).uniform(0.1, 2.0, sys_.idx.state_dim)
    for start in (None, y0):
        _assert_close(*_both(sm, sys_, y0=start))
    before = sm.simulate(sys_, TIMES, **TOL)
    sys_.c_k = sys_.c_k * 1.7  # an invented parameter change: the constants follow the System
    sys_.B_i = sys_.B_i + 0.3
    sys_.tf_scale = 1.9
    rr, core = _both(sm, sys_)
    _assert_close(rr, core)
    assert np.max(np.abs(core - before)) > 1e-3
    used = _used()
    assert used["core"] == 4 and used["sbmlsim"] == 0, used  # three core calls above, and `before`


@needs_core
def test_one_time_is_the_start_state():
    sys_, sm = _small(0)
    sys_.backend = "core"
    assert np.array_equal(sm.simulate(sys_, [0.0], **TOL), sys_.y0()[None, :])


@needs_core
def test_a_synthetic_network_run_under_the_core(tmp_path):
    """A generated input set (tests/synthetic_network.py) through the run's own path: ``--backend core``."""
    from phoskintime.networkmodel.run import api
    from tests.synthetic_network import write_network, write_network_config

    paths = write_network(tmp_path / "in", 6, seed=3)
    conf = write_network_config(tmp_path / "in", paths)
    out = {}
    for backend in ("sbmlsim", "core"):
        prob = api.problem(conf, ["--initial-condition-policy", "data", "--backend", backend],
                           work_dir=tmp_path / backend)
        assert prob.sys.backend == backend
        from phoskintime.networkmodel.sim.simulate_sbml import simulate

        out[backend] = simulate(prob.sys, TIMES, **TOL)
    _assert_close(out["sbmlsim"], out["core"])
    used = _used()
    assert used["core"] == 1 and used["fallback_reasons"] == [], used


def _assert_fallback(sm, sys_, caplog, reason):
    """Under "core", two calls return roadrunner's array bit for bit, with one logged line naming ``reason``."""
    log = logging.getLogger("tests.core_backend")
    with pytest.MonkeyPatch.context() as mp:  # setup_logger replaces a logger's handlers and does not propagate
        mp.setattr("phoskintime.config.logconf.setup_logger", lambda *a, **k: log)
        with caplog.at_level(logging.WARNING, logger=log.name):
            rr, core = _both(sm, sys_)
            again = sm.simulate(sys_, TIMES, **TOL)
    assert np.array_equal(rr, core) and np.array_equal(rr, again)
    lines = [r.getMessage() for r in caplog.records if "[Backend]" in r.getMessage()]
    assert len(lines) == 1 and reason in lines[0], lines
    used = _used()
    assert used["core"] == 0 and used["sbmlsim"] == 2 and reason in used["fallback_reasons"][0]


def test_without_the_package_roadrunner_computes(monkeypatch, caplog):
    sys_, sm = _small(0)
    monkeypatch.setitem(_pysys.modules, "phoskintime_core", None)  # import raises ImportError
    _assert_fallback(sm, sys_, caplog, "not importable")


def test_a_model_with_initial_assignments_stays_on_roadrunner(caplog):
    sys_, sm = _small(0)
    sm._initial = True  # as for per-layer rest states or {P0}-type formulas
    _assert_fallback(sm, sys_, caplog, "initial assignments")


@needs_core
def test_an_unknown_parameter_id_is_never_dropped(monkeypatch, caplog):
    sys_, sm = _small(0)
    constants = sm._constants

    def with_extra(s):
        return {**constants(s), "not_a_constant": 1.0}

    sys_.backend = "core"
    sm.simulate(sys_, TIMES, **TOL)  # builds the core model
    from phoskintime.networkmodel.sim import core_runtime

    core_runtime.reset()
    monkeypatch.setattr(sm, "_constants", with_extra)
    monkeypatch.setattr(sm, "set_parameters", lambda s, rr=None, init=False: None)
    _assert_fallback(sm, sys_, caplog, "not_a_constant")


@needs_core
def test_a_model_the_core_refuses_stays_on_roadrunner(monkeypatch, caplog):
    import phoskintime_core
    from phoskintime_core._core import UnsupportedError

    class Refusing:
        @staticmethod
        def from_sbml(*a, **k):
            raise UnsupportedError("an invented construct")

    monkeypatch.setattr(phoskintime_core, "Model", Refusing)
    sys_, sm = _small(0)
    _assert_fallback(sm, sys_, caplog, "an invented construct")


@needs_core
def test_descending_times_are_left_to_roadrunner():
    """The core is not asked; roadrunner refuses them as it does today."""
    sys_, sm = _small(0)
    sys_.backend = "core"
    with pytest.raises(RuntimeError, match="increase along the vector"):
        sm.simulate(sys_, [0.0, 2.0, 1.0], **TOL)
    used = _used()
    assert used["core"] == 0 and "ascending" in used["fallback_reasons"][0]


@needs_core
def test_a_failed_solve_is_not_a_fallback():
    sys_, sm = _small(0)
    sys_.backend = "core"
    with pytest.raises(RuntimeError, match="phoskintime-core"):
        sm.simulate(sys_, TIMES, rtol=1e-10, atol=1e-10, max_steps=1)
    assert _used()["sbmlsim"] == 0
