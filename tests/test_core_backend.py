"""The run option ``backend = "core"`` (sim.core_runtime): simulation and point evaluations in phoskintime-core,
checked against roadrunner on invented systems; libroadrunner stays the reference and the default.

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


def _rule_ids(sm):
    """Every assignment-rule id of the System's SBML model."""
    import libsbml

    model = libsbml.readSBMLFromString(sm.sbml).getModel()
    return [r.getVariable() for r in model.getListOfRules() if r.isAssignment()]


def _points(sm, sys_, ids):
    """rates and values at invented states and times, under each backend."""
    rng = np.random.default_rng(3)
    states = [(t, rng.uniform(0.05, 3.0, sys_.idx.state_dim)) for t in (0.0, 0.7, 4.0, 11.0, 30.0)]
    out = {}
    for backend in ("sbmlsim", "core"):
        sys_.backend = backend
        out[backend] = (np.array([sm.rates(sys_, t, y) for t, y in states]),
                        np.array([sm.values(sys_, t, y, ids) for t, y in states]))
    return out


def _point_used():
    from phoskintime.networkmodel.sim import core_runtime

    return core_runtime.record()["point_evaluation"]


@needs_core
@FAMILIES
def test_rates_and_every_assignment_are_roadrunners(model_id):
    sys_, sm = _small(model_id)
    ids = _rule_ids(sm)
    assert ids
    for _ in range(2):
        out = _points(sm, sys_, ids)
        for k in (0, 1):
            _assert_close(out["sbmlsim"][k], out["core"][k])
        sys_.c_k = sys_.c_k * 1.7  # invented parameter change
        sys_.tf_scale = 1.9
    used = _point_used()
    assert used["core"] == 20 and used["sbmlsim"] == 0, used


@needs_core
def test_an_id_the_core_does_not_select_falls_back_per_call(caplog):
    sys_, sm = _small(0)
    y = np.ones(sys_.idx.state_dim)
    ids = _rule_ids(sm)[:2]
    concentration = "[P_P0]"  # roadrunner's concentration selection; the core has no such id
    sys_.backend = "sbmlsim"
    want = sm.values(sys_, 1.0, y, ids + [concentration])
    sys_.backend = "core"
    assert np.array_equal(sm.values(sys_, 1.0, y, ids + [concentration]), want)
    _assert_close(want[:2], sm.values(sys_, 1.0, y, ids))  # the next call is the core's again
    used = _point_used()
    assert used["sbmlsim"] == 1 and used["core"] == 1, used


def test_point_evaluations_that_read_the_start_are_roadrunners_bit_for_bit():
    sys_, sm = _small(0)
    ids = _rule_ids(sm)
    sm._derived = True  # as for derived groups or {P0}-type formulas
    out = _points(sm, sys_, ids)
    assert all(np.array_equal(out["sbmlsim"][k], out["core"][k]) for k in (0, 1))
    assert _point_used()["core"] == 0 and _point_used()["sbmlsim"] == 10


@needs_core
def test_the_core_runtime_reproduces_the_golden_trajectories():
    from phoskintime.networkmodel.sim import conformance

    r = conformance.run(runtimes=("core",))
    assert set(r["model"]) == set(conformance.MODELS)
    assert r["ok"].eq(True).all(), r.to_string()


def test_the_core_runtime_is_reported_as_skipped_without_the_package(monkeypatch):
    from phoskintime.networkmodel.sim import conformance

    monkeypatch.setattr(conformance, "find_spec", lambda name: None)
    r = conformance.run(runtimes=("core",))
    assert r["ok"].isna().all() and r["note"].str.startswith("skipped").all()


def _tables(sm, sys_):
    """The trajectory with rules and a reaction, as the exports read it (SbmlModel.trajectory), per backend."""
    import libsbml

    model = libsbml.readSBMLFromString(sm.sbml).getModel()
    ids = _rule_ids(sm) + [r.getId() for r in model.getListOfReactions()]
    out = {}
    for backend in ("sbmlsim", "core"):
        sys_.backend = backend
        out[backend] = sm.trajectory(sys_, TIMES, sys_.y0(), ids, **TOL)
    return out, ids


@needs_core
@FAMILIES
def test_trajectories_with_rules_and_reactions(model_id):
    sys_, sm = _small(model_id)
    out, ids = _tables(sm, sys_)
    assert out["core"].shape == (TIMES.size, sys_.idx.state_dim + len(ids))
    _assert_close(out["sbmlsim"], out["core"])
    used = _used()
    assert used["core"] == 1 and used["sbmlsim"] == 0, used


def test_trajectory_of_one_time_is_the_start():
    sys_, sm = _small(0)
    ids = _rule_ids(sm)[:3]
    sys_.backend = "sbmlsim"
    got = sm.trajectory(sys_, [0.0], sys_.y0(), ids, **TOL)
    assert got.shape == (1, sys_.idx.state_dim + 3)
    assert np.array_equal(got[0, :sys_.idx.state_dim], sys_.y0())
    assert np.array_equal(got[0, sys_.idx.state_dim:], sm.values(sys_, 0.0, sys_.y0(), ids))


@needs_core
def test_the_export_tables_and_time_resolved_of_one_run(tmp_path):
    """The users of ``trajectory`` on one invented run: assignment exports and the time-resolved evaluation."""
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.run.export import assignment_ids, export_assignments
    from phoskintime.networkmodel.sim.simulate_sbml import model_of
    from tests.synthetic_network import write_network, write_network_config

    paths = write_network(tmp_path / "in", 6, seed=3)
    conf = write_network_config(tmp_path / "in", paths)
    out = {}
    for backend in ("sbmlsim", "core"):
        prob = api.problem(conf, ["--initial-condition-policy", "data", "--backend", backend],
                           work_dir=tmp_path / backend)
        s = prob.sys
        ids = assignment_ids(s.idx, "S", "site") + assignment_ids(s.idx, "K", "kinase")
        out[backend] = export_assignments(s, ids, TIMES)
        assert out[backend].shape == (TIMES.size, len(ids))
        assert model_of(s).state_map  # the model of this backend's System
    _assert_close(out["sbmlsim"], out["core"])
    assert _used()["core"] == 1


def _example(tmp_path, mechanism, policy):
    """(System, fresh SbmlModel) of the generated example project."""
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    args = ["--initial-condition-policy", policy]
    if mechanism:
        args += ["--mechanism", str(M.MODELS_DIR / "examples" / f"{mechanism}.toml")]
    sys_ = api.problem(api.write_example(tmp_path / "proj"), args, work_dir=tmp_path / "w").sys
    code = getattr(getattr(sys_, "mechanism", None), "model_code", None)
    return sys_, SbmlModel(sys_, int(code or 0))


STARTS = pytest.mark.parametrize(
    "mechanism, policy, reads_start",
    [(None, "per_layer", False), ("activator_repressor", "data", True), ("site_weighted_activity", "per_layer", True),
     ("delayed_transcription", "data", True)],
    ids=["per_layer rest states", "derived group", "initial amounts in the rates", "delay chain"])


@needs_core
@STARTS
def test_initial_assignments_read_the_given_start_state(tmp_path, mechanism, policy, reads_start):
    """A start with ``y0`` away from the SBML file's amounts: the core backend (``y0_mode="initial"``) and roadrunner
    agree on the start state, the trajectory, the rules and the rates after it. Roadrunner evaluates from ``y0``
    because ``set_parameters`` writes ``init(<id>)`` on ``rr.model``: the same write on the RoadRunner object
    (``rr["init(<id>)"]``) after the amounts would discard them (libroadrunner 2.12). Point evaluations that read
    quantities of the start stay on roadrunner, which stands at the core trajectory's start."""
    sys_, sm = _example(tmp_path, mechanism, policy)
    assert sm._initial
    other = 1.7 * sys_.data_y0() + 0.1
    ids = _rule_ids(sm)
    point = np.linspace(0.2, 2.0, other.size)
    out = {}
    for backend in ("sbmlsim", "core"):
        sys_.backend = backend
        start = sm.initial_state(sys_, t0=0.0, y0=other)
        traj = sm.trajectory(sys_, TIMES, other, ids, **TOL)
        out[backend] = start, traj, sm.rates(sys_, 3.0, point)
    for k in range(3):
        _assert_close(out["sbmlsim"][k], out["core"][k])
    # the start matters: another one gives another trajectory
    assert np.max(np.abs(sm.simulate(sys_, TIMES, **TOL) - out["core"][1][:, :other.size])) > 1e-3
    used, points = _used(), _point_used()
    assert used["core"] == 2 and used["sbmlsim"] == 0, used
    assert (points["sbmlsim"] == 1) == reads_start and (points["core"] == 0) == reads_start, points


def _rest_used():
    from phoskintime.networkmodel.sim import core_runtime

    return core_runtime.record()["steady_state"]


def _rest(sm, sys_):
    """Per backend: (rest state, its record, the rest report there and at the data state)."""
    out = {}
    for backend in ("sbmlsim", "core"):
        sys_.backend = backend
        y = sm.steady_state(sys_, t0=0.0, guess=sys_.data_y0(), tol=1e-8)
        assert y is not None, sm.last_steady_state
        out[backend] = y, dict(sm.last_steady_state), [sm.rest_report(sys_, 0.0, x) for x in (y, sys_.data_y0())]
    return out


def _assert_same_rest(out):
    (y, rec, at), (y2, rec2, at2) = out["sbmlsim"], out["core"]
    _assert_close(y, y2)
    assert rec["accepted"] and rec2["accepted"] and rec2["backend"] == "core"
    assert rec2["method_label"] == rec["method_label"] and rec2["max_abs_rate"] <= rec2["tolerance"]
    for a, b in zip(at, at2):
        assert a["eigenvalues"] == b["eigenvalues"]
        assert abs(a["min_state"] - b["min_state"]) <= 1e-6 * max(1.0, abs(a["min_state"]))
        assert b["max_real_eigenvalue"] == pytest.approx(a["max_real_eigenvalue"], rel=1e-6)
    assert at2[0]["max_abs_rate"] <= 1e-8 and at[0]["max_abs_rate"] <= 1e-8
    assert at2[1]["max_abs_rate"] == pytest.approx(at[1]["max_abs_rate"], rel=1e-6)


@needs_core
@FAMILIES
def test_the_rest_state_and_report_are_roadrunners(model_id):
    sys_, sm = _small(model_id)
    _assert_same_rest(_rest(sm, sys_))
    used = _rest_used()
    assert used["core"] == 3 and used["sbmlsim"] == 0, used  # one solve, two reports


@needs_core
@pytest.mark.parametrize("mechanism, policy, reports_in_core",
                         [(None, "per_layer", True), ("kinase_complex", "data", True),
                          ("activator_repressor", "data", False), ("site_weighted_activity", "per_layer", False)],
                         ids=["per_layer rest states", "conservation law", "derived group",
                              "initial amounts in the rates"])
def test_the_rest_state_of_the_example_project(tmp_path, mechanism, policy, reports_in_core):
    """Reports of a model whose rates read quantities evaluated at the start stay on roadrunner."""
    sys_, sm = _example(tmp_path, mechanism, policy)
    _assert_same_rest(_rest(sm, sys_))
    used = _rest_used()
    assert (used["core"], used["sbmlsim"]) == ((3, 0) if reports_in_core else (1, 2)), used


@needs_core
def test_a_run_set_simulated_time_limit_is_roadrunners():
    """The core has no limit on simulated time."""
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    sys_, sm = _small(0)
    sys_.backend = "core"
    sm.steady_state(sys_, t0=0.0, guess=sys_.data_y0(), tol=1e-8, options=SteadyStateOptions(max_time=1e5))
    used = _rest_used()
    assert used["core"] == 0 and "steady_state_max_time" in used["fallback_reasons"][0]
    assert "backend" not in sm.last_steady_state


@needs_core
def test_a_rest_state_accepted_only_by_the_cores_rounding_floor_is_roadrunners(monkeypatch):
    sys_, sm = _small(0)
    sys_.backend = "core"
    core = sm._core_simulator(sys_)

    class Floor:
        constant_ids = core.model.constant_ids

        def steady_state(self, *a, **k):
            return {"accepted": True, "max_abs_rate": 1.0}

    monkeypatch.setattr(core, "model", Floor())
    y = sm.steady_state(sys_, t0=0.0, guess=sys_.data_y0(), tol=1e-8)
    used = _rest_used()
    assert y is not None and used["core"] == 0 and "rounding floor" in used["fallback_reasons"][0]
