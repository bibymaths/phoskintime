"""``backend = "core"`` of the experiments (``sim.run.simulate``) and of the Explorer's scenarios, draws and bands:
phoskintime-core's ``run_scenarios`` gives sbmlsim's trajectories at ``sim.run.TOLERANCES`` to 1e-6 of each variable's
largest value, on the golden models and the synthetic run of ``test_explorer_pipeline``. A model the core refuses is
simulated by sbmlsim and counted; a failed solve is raised."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.sim import conformance, core_runtime
from phoskintime.networkmodel.sim import run as sim_run
from tests.test_explorer_pipeline import RUN, _write_run, run as explore

pytest.importorskip("phoskintime_core")

TIMES = (0.0, 5.0, 10.0, 30.0, 60.0, 120.0)


def _close(a, b, rel: float = 1e-6):
    """``a`` and ``b`` [..., time, variable]: 1e-6 of each variable's largest value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
    scale = np.nanmax(np.abs(a), axis=tuple(range(a.ndim - 1)), keepdims=True)
    diff = np.nan_to_num(np.abs(b - a))
    assert (diff <= rel * np.maximum(np.nan_to_num(scale), 1e-9)).all(), float((diff / np.maximum(scale, 1e-9)).max())


def _wide(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame.pivot(index=["scenario", "time"], columns="variable", values=column).to_numpy(float)


@pytest.mark.parametrize("name", conformance.MODELS)
def test_experiments_and_their_bands_are_sbmlsims(name):
    """Every perturbation kind, a timed window (values read at the change times), draws and their quantiles."""
    model = sim.load(conformance.GOLDEN / f"{name}.xml")
    kinase, gene = model.kinases[0], model.genes[0]
    experiments = [
        sim.Experiment("base", times=TIMES),
        sim.Experiment("knockout", (sim.Perturbation("knockout", kinase),), TIMES),
        sim.Experiment("window", (sim.Perturbation("inhibit", kinase, fraction=0.5, t_on=10.0, t_off=60.0),), TIMES),
        sim.Experiment("pulse", (sim.Perturbation("pulse", kinase, t_off=5.0, tau=10.0),), TIMES),
        sim.Experiment("synthesis", (sim.Perturbation("knockdown", gene, fraction=0.5, t_on=7.0),), TIMES),
        *sim.preset("dose_response", model, target=kinase, times=TIMES),
    ]
    experiments += [e for e in conformance.golden_experiments(name)
                    if any(p.kind == "remove_edge" for p in e.perturbations)]
    ids = [i for i in (f"ck_{kinase}", f"A_{gene}") if i in model.parameters]
    rng = np.random.default_rng(1)
    draws = pd.DataFrame({i: model.parameters[i] * rng.uniform(0.5, 1.5, 5) for i in ids})
    variables = sim_run.outputs(model) + sorted(v for v in model.rules() if v.startswith(("S_", "TFinput_")))
    core_runtime.reset()
    a = sim.simulate(model, experiments, draws=draws, variables=variables)
    assert core_runtime.record()["scan"] == {"core": 0, "sbmlsim": 0, "fallback_reasons": []}
    b = sim.simulate(model, experiments, draws=draws, variables=variables, backend="core")
    n = a.trajectories.scenario.nunique()
    assert core_runtime.record()["scan"] == {"core": 6 * n, "sbmlsim": 0, "fallback_reasons": []}
    assert a.engine["runtime"] == "sbmlsim (local)" and b.engine["runtime"] == "phoskintime-core"
    pd.testing.assert_frame_equal(a.trajectories[["scenario", "time", "variable"]],
                                  b.trajectories[["scenario", "time", "variable"]])
    _close(_wide(a.trajectories, "value"), _wide(b.trajectories, "value"))
    for q in ("q0.025", "q0.5", "q0.975"):  # fold changes
        _close(_wide(a.bands, q), _wide(b.bands, q))


def test_a_refused_model_is_simulated_by_sbmlsim(monkeypatch):
    from phoskintime_core import Model
    from phoskintime_core._core import UnsupportedError

    def refuse(*a, **k):
        raise UnsupportedError("unsupported: invented")

    monkeypatch.setattr(Model, "from_sbml", refuse)
    monkeypatch.setattr(core_runtime.ScanModel, "_kept", type(core_runtime.ScanModel._kept)())
    model = sim.load(conformance.GOLDEN / "distributive.xml")
    exp = sim.preset("timecourse", model, times=TIMES)
    core_runtime.reset()
    a, b = sim.simulate(model, exp), sim.simulate(model, exp, backend="core")
    pd.testing.assert_frame_equal(a.trajectories, b.trajectories)
    record = core_runtime.record()["scan"]
    assert (record["core"], record["sbmlsim"]) == (0, 1) and "invented" in record["fallback_reasons"][0]
    assert b.engine["runtime"] == "sbmlsim (local)"


def test_a_failed_solve_is_raised_not_a_fallback(monkeypatch):
    monkeypatch.setattr(sim_run, "CORE_MAX_STEPS", 3)
    model = sim.load(conformance.GOLDEN / "distributive.xml")
    core_runtime.reset()
    with pytest.raises(RuntimeError, match="phoskintime-core"):
        sim.simulate(model, sim.preset("timecourse", model, times=TIMES), backend="core")
    assert core_runtime.record()["scan"]["sbmlsim"] == 0


@pytest.fixture(scope="module")
def explorer(tmp_path_factory):
    from phoskintime.networkmodel.app import explorer as ex
    from phoskintime.networkmodel.app.backend import Session

    session = Session(tmp_path_factory.mktemp("explorer") / "ws")
    folder = tmp_path_factory.mktemp("runs") / RUN
    folder.mkdir()
    _write_run(folder)
    session.open_run(folder)
    x = ex.Explorer(session)
    yield x
    if x._engine is not None:
        x._engine[0].terminate()
        x._engine[0].join(5)


@pytest.mark.parametrize("spec", [
    {"preset": "dose_response", "target": "EGFR", "bands": True},  # scenarios and posterior bands
    {"preset": "inhibit", "target": "EGFR", "after_data": {"mode": "gp", "draws": 8, "seed": 1},  # GP draws
     "grid": {"t_end": 240.0, "n": 1200, "spacing": "log"}, "focus": ["P_EGFR", "X_EGFR_T_693"]},
], ids=["posterior", "gp"])
def test_the_explorers_scenarios_and_bands_are_sbmlsims(explorer, spec):
    res, engines = {}, {}
    for backend in ("sbmlsim", "core"):
        explorer.backend = backend
        explorer._results.clear()
        explorer._curves.clear()
        key = explore(explorer, **spec)
        r = explorer._results[key]
        res[backend] = {"values": r["values"].copy(), "bands": r.get("bands"),
                        "fine": r["fine"] and {v: x.copy() for v, x in r["fine"]["values"].items()}}
        engines[backend] = r.get("engine")
    a, b = res["sbmlsim"], res["core"]
    assert engines["sbmlsim"] is None
    assert engines["core"]["core"] > len(a["values"]) and engines["core"]["sbmlsim"] == 0, engines
    # the Explorer keeps float32
    _close(a["values"], b["values"], rel=2e-6)
    for v, x in (a["fine"] or {}).items():
        _close(x[..., None], b["fine"][v][..., None], rel=2e-6)
    assert a["bands"] and set(a["bands"]) == set(b["bands"])
    for scenario, quantiles in a["bands"].items():
        for q, x in quantiles.items():
            _close(x, b["bands"][scenario][q], rel=2e-6)
