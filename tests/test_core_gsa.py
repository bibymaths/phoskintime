"""``backend = "core"`` of Morris and Sobol (``sim.core_gsa``): the run's Morris, the Morris per observable and the
temporal Sobol analysis, against SALib and sbmlsim on invented models.

The core's designs and bootstrap use their own random streams, so parity is statistical (owner decision 2026-12-30).
The rules, fixed before measuring:

1. **Same sample matrix.** Both engines simulate one sample matrix, drawn with a fixed seed by the reference's design.
   A response agrees when ``|y_core - y_ref| <= 1e-6 * max|y_ref|`` over every sample. For every response that agrees,
   the indices agree within 1e-6: Morris ``mu``, ``mu_star``, ``sigma`` relative to the response's largest ``mu_star``;
   Sobol ``S1``, ``ST`` absolute (their scale is 1). Every response of these tests must agree. The bootstrap intervals
   come from different random streams and are not compared point by point.
2. **Independent samples.** Each engine draws its own design with the fixed seed. For every parameter and response the
   intervals ``[v - conf, v + conf]`` of the two engines overlap: Morris ``mu_star``, Sobol ``S1`` and ``ST`` (``mu``
   and ``sigma`` have no interval). The rule takes rule 1's resolution (owner decision 2026-12-30): intervals are
   compared for the indices above 1e-6 of the response's largest index; an index below that on both engines is an
   agreeing zero. (A parameter which does not move a response has indices of the solver's noise, with intervals of the
   same size, which need not overlap.)

Solver tolerances: rtol 1e-10, atol 1e-12."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.sim import core_gsa, core_runtime
from tests import cov_analysis_helpers as H

pytest.importorskip("phoskintime_core")

from phoskintime_core import gsa  # noqa: E402

PARAMS = ["ck_EGFR", "ck_MAPK1", "A_EGFR", "D_EGFR"]
MEASURED: list = []  # rule 1's differences of this session, relative as the rule states them


@pytest.fixture(autouse=True)
def _counts():
    core_runtime.reset()
    yield
    core_runtime.reset()


def _used():
    return core_runtime.record()["gsa"]


def _outputs_agree(ref, core):
    """Rule 1's condition, per response (the last axes), over the samples (the first)."""
    ref, core = np.asarray(ref, float), np.asarray(core, float)
    assert ref.shape == core.shape and np.isfinite(ref).all()
    worst = (np.abs(core - ref).max(axis=0) / np.maximum(np.abs(ref).max(axis=0), 1e-300)).max()
    MEASURED.append(("outputs", float(worst)))
    assert worst <= 1e-6, worst
    return worst


def _morris_close(ref, core):
    """Rule 1 of one scalar response's table (rows: parameters)."""
    scale = np.abs(np.asarray(ref["mu_star"], float)).max()
    for key in ("mu", "mu_star", "sigma"):
        diff = np.abs(np.asarray(core[key], float) - np.asarray(ref[key], float)).max()
        MEASURED.append((key, float(diff / scale)))
        assert diff <= 1e-6 * scale, (key, diff, scale)


def _overlap(a, a_conf, b, b_conf):
    """Rule 2 of one response (its parameters); NaN (not estimated) must be NaN on both sides."""
    a, a_conf, b, b_conf = (np.asarray(x, float) for x in (a, a_conf, b, b_conf))
    assert np.array_equal(np.isnan(a), np.isnan(b))
    if np.isnan(a).all():
        return
    size = np.fmax(np.abs(a), np.abs(b))
    above = size > 1e-6 * np.nanmax(size)  # else an agreeing zero
    gap = np.abs(a[above] - b[above]) - (a_conf[above] + b_conf[above])
    assert gap.max() <= 0.0, gap.max()


# ------------------------------------------------------------------------------------------------ the run's Morris

class _Config:
    def __init__(self, rc):
        self.rc = rc
        self.over = dict(SENSITIVITY_TRAJECTORIES=8, SENSITIVITY_LEVELS=4, SENSITIVITY_PERTURBATION=0.2,
                         SENSITIVITY_TOP_CURVES=3, ODE_REL_TOL=1e-10, ODE_ABS_TOL=1e-12)

    def __getattr__(self, name):
        return self.over[name] if name in self.over else getattr(self.rc, name)


@pytest.fixture
def run_morris(tmp_path, monkeypatch):
    """``run(backend)`` -> (indices by parameter, responses) of ``run_sensitivity_analysis`` on the synthetic run."""
    from phoskintime.networkmodel.run import config as run_config
    from phoskintime.networkmodel.uncertainty import sensitivity as SA

    problem = H.synthetic_problem()
    with H.run_mode(H.synthetic_run()[0]):
        of = run_config.of
        monkeypatch.setattr(run_config, "of", lambda obj=None: _Config(of(obj)))
        monkeypatch.setattr(SA, "_plot_perturbation_cloud", lambda *a, **k: None)
        params = H.at_theta_hat(problem)

        def run(backend):
            monkeypatch.setattr(problem.sys, "backend", backend, raising=False)
            out = tmp_path / backend
            table = SA.run_sensitivity_analysis(problem.sys, problem.net.idx, params, out, seed=11)
            y = pd.read_csv(out / "sensitivity_model_responses.csv")["response"].to_numpy()
            return table.set_index("Parameter").sort_index(), y

        yield run


def test_the_runs_morris_on_one_sample_matrix(run_morris, monkeypatch):
    from SALib.sample import morris

    seen = {}
    sample = morris.sample

    def keep(problem, **kwargs):
        seen["problem"], seen["x"] = problem, sample(problem, **kwargs)
        return seen["x"]

    monkeypatch.setattr(morris, "sample", keep)
    ref, y_ref = run_morris("sbmlsim")
    bounds = np.asarray(seen["problem"]["bounds"], float)
    unit = (seen["x"] - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    monkeypatch.setattr(core_gsa, "morris_design", lambda *a, **k: (unit, seen["x"]))
    core_runtime.reset()
    core, y_core = run_morris("core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    assert core_runtime.record()["simulation"]["sbmlsim"] == 0
    _outputs_agree(y_ref, y_core)
    _morris_close(ref, core)


def test_the_runs_morris_on_independent_designs(run_morris):
    ref, _ = run_morris("sbmlsim")
    core_runtime.reset()
    core, _ = run_morris("core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    _overlap(ref["mu_star"], ref["mu_star_conf"], core["mu_star"], core["mu_star_conf"])


# ------------------------------------------------------------------------------- designs over the SBML model

@pytest.fixture(scope="module")
def sbml(tmp_path_factory):
    import phoskintime.networkmodel.exchange.sbml as sx
    from phoskintime.networkmodel.exchange.sbml_model import write_sbml
    from tests.test_export_petab import Sys

    s = Sys(0)
    path = tmp_path_factory.mktemp("core_gsa") / "model.xml"
    assert write_sbml(sx.make_plan(s, s.p, model_code=0), s, path)["errors"] == 0
    return path


OBS = {"egfr": "P_EGFR + X_EGFR_T_693 + X_EGFR_Y_1172", "mapk": "P_MAPK1"}
SCAN = dict(observables=OBS, trajectories=6, levels=4, seed=3, end=30.0, steps=12)


def _by_observable(sbml, monkeypatch, engine):
    """(table, responses [sample, observable]) of ``sim.sensitivity.by_observable``."""
    from phoskintime.networkmodel.sim import sensitivity as S

    seen = {}
    if engine == "sbmlsim":
        indices = S.indices
        monkeypatch.setattr(S, "indices", lambda kind, result, **kw: (seen.setdefault("y", np.stack(
            [np.asarray(result.ds[o].values, float).reshape(-1) for o in OBS], axis=1)),
            indices(kind, result, **kw))[1])
    else:
        estimate = core_gsa.estimate
        monkeypatch.setattr(core_gsa, "estimate", lambda y, *a: (seen.setdefault("y", y), estimate(y, *a))[1])
    table, result = S.by_observable(sbml, PARAMS, engine=engine, **SCAN)
    assert set(result.index("mu_star").dims) == {"parameter", "observable"}
    monkeypatch.undo()
    return table.set_index(["observable", "Parameter"]).sort_index(), seen["y"]


def test_the_morris_per_observable_on_one_sample_matrix(sbml, monkeypatch):
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulation.sampling.designs import unit_cube

    from phoskintime.networkmodel.sim import sensitivity as S
    from phoskintime.networkmodel.sim.model import load

    ref, y_ref = _by_observable(sbml, monkeypatch, "sbmlsim")
    model = load(sbml)
    built = S.design("morris", S.bound_distributions(model, PARAMS), 6, seed=3, levels=4, model=sbml,
                     simulation=Simulation(start=0.0, end=30.0, steps=12))
    cube = unit_cube(built.design, len(PARAMS))  # level k at (k + 0.5) / 4
    monkeypatch.setattr(gsa, "morris_sample", lambda *a, **k: (cube * 4 - 0.5) / 3)
    core_runtime.reset()
    core, y_core = _by_observable(sbml, monkeypatch, "core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    _outputs_agree(y_ref, y_core)
    for oid in OBS:
        _morris_close(ref.loc[oid], core.loc[oid])


def test_the_morris_per_observable_on_independent_designs(sbml, monkeypatch):
    ref, _ = _by_observable(sbml, monkeypatch, "sbmlsim")
    core_runtime.reset()
    core, _ = _by_observable(sbml, monkeypatch, "core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    for oid in OBS:
        a, b = ref.loc[oid], core.loc[oid]
        _overlap(a["mu_star"], a["mu_star_conf"], b["mu_star"], b["mu_star_conf"])


PROTEINS = ["EGFR", "MAPK1"]


def _sobol(sbml, engine, n=64):
    from phoskintime.networkmodel.analysis import temporal_sensitivity as ts

    tables, design, failed = ts.run_gsa(sbml, PARAMS, PROTEINS, n_samples=n, engine=engine)
    assert design["method"] == "sobol" and failed == {p: 0 for p in PROTEINS}
    return {p: t.set_index(["parameter", "time"]).sort_index() for p, t in tables.items()}


def test_the_sobol_indices_on_one_sample_matrix(sbml, monkeypatch):
    from sbmlsim.sensitivity import indices
    from sbmlsim.simulation.sampling.designs import unit_cube

    seen = {}
    sobol = indices.sobol

    def keep(result, **kwargs):
        dim = next(n for n in result.ds.sizes if n != "time")
        seen["y"] = np.stack([result.ds[f"tot_{i}"].transpose(dim, "time").values for i in range(2)], axis=2)
        return sobol(result, **kwargs)

    from sbmlsim.simulation.sampling import designs

    built = designs.sobol

    def keep_design(*args, **kwargs):
        seen["dim"] = built(*args, **kwargs)
        return seen["dim"]

    monkeypatch.setattr(indices, "sobol", keep)
    monkeypatch.setattr(designs, "sobol", keep_design)
    ref = _sobol(sbml, "sbmlsim")
    cube = unit_cube(seen["dim"].design, len(PARAMS))
    monkeypatch.setattr(gsa, "saltelli", lambda *a, **k: cube)
    estimate = core_gsa.estimate
    captured = {}
    monkeypatch.setattr(core_gsa, "estimate", lambda y, *a: (captured.setdefault("y", y), estimate(y, *a))[1])
    core_runtime.reset()
    core = _sobol(sbml, "core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    _outputs_agree(seen["y"], captured["y"])
    for p in PROTEINS:
        for key in ("S1", "ST"):
            a, b = ref[p][key].to_numpy(), core[p][key].to_numpy()
            assert np.array_equal(np.isnan(a), np.isnan(b))
            assert np.isnan(a[core[p].index.get_level_values("time") == 0.0]).all()  # the start does not vary
            MEASURED.append((key, float(np.nanmax(np.abs(a - b)))))
            assert np.nanmax(np.abs(a - b)) <= 1e-6, (p, key, np.nanmax(np.abs(a - b)))


def test_the_sobol_indices_on_independent_designs(sbml):
    ref = _sobol(sbml, "sbmlsim")
    core_runtime.reset()
    core = _sobol(sbml, "core")
    assert _used() == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    for p in PROTEINS:
        times = ref[p].index.get_level_values("time")
        for time in times.unique():  # one response: a protein's total amount at one time
            a, b = ref[p][times == time], core[p][times == time]
            for key in ("S1", "ST"):
                _overlap(a[key], a[f"{key}_conf"], b[key], b[f"{key}_conf"])


# ------------------------------------------------------------------------------------------------------ fallbacks

def test_what_the_core_cannot_take_stays_with_sbmlsim_and_is_counted(sbml):
    from sbmlsim.simulation.observables import Formula

    from phoskintime.networkmodel.sim import sensitivity as S

    table, _ = S.by_observable(sbml, PARAMS[:2], observables=[Formula(id="m", formula="mean(P_EGFR)")],
                               trajectories=2, end=10.0, steps=4, num_resamples=10, engine="core")
    assert len(table) == 2
    used = _used()
    assert (used["core"], used["sbmlsim"]) == (0, 1) and "sbmlsim formulas" in used["fallback_reasons"][0]
    assert core_gsa.Scan.of(sbml, ["no_such"], ["P_EGFR"]) is None
    assert core_gsa.Scan.of(sbml, PARAMS, ["no_such"]) is None
    assert _used()["sbmlsim"] == 3


def test_without_the_package_every_analysis_is_refused_and_counted(monkeypatch):
    monkeypatch.setitem(sys.modules, "phoskintime_core", None)
    assert core_gsa.morris_design({"num_vars": 2, "bounds": [[0, 1]] * 2}, 4, 4, 0) is None
    used = _used()
    assert (used["core"], used["sbmlsim"]) == (0, 1) and "not importable" in used["fallback_reasons"][0]
