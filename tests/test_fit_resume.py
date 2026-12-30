"""A fit resumed from a runs folder with a gap: a start is identified by the index in its run file's name
(``<id>_run_<k>.json``), not by its position among the files that are there."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from phoskintime.networkmodel.fit import fit_core, fit_sbmlsim, fit_scipy
from phoskintime.networkmodel.run import api
from tests.cov_fit_helpers import isolated_runtime


@pytest.fixture(scope="module")
def example_problem(tmp_path_factory):
    base = tmp_path_factory.mktemp("fit_resume")
    with isolated_runtime():
        conf = api.write_example(base / "project", n_starts=3, cores=1)
        yield api.problem(conf, work_dir=base / "work")


needs_core = pytest.mark.skipif(importlib.util.find_spec("phoskintime_core") is None,
                                reason="phoskintime_core (optional) is not installed")


@pytest.mark.parametrize("engine, backend",
                         [(fit_sbmlsim, "sbmlsim"), (fit_scipy, "sbmlsim"),
                          pytest.param(fit_scipy, "core", marks=needs_core),
                          pytest.param(fit_core, "sbmlsim", marks=needs_core)],
                         ids=["sbmlsim", "scipy", "scipy on the core", "core engine"])
def test_a_resume_runs_exactly_the_missing_starts(example_problem, engine, backend, tmp_path, monkeypatch):
    from sbmlsim.fit import runner as sbml_runner

    prob = example_problem
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0,
           "options": {**prob.settings.get("options", {}), "backend": backend}}
    ran = []
    if engine is fit_core:
        from phoskintime_core import runs as core_runs

        store_run = core_runs.store_run
        monkeypatch.setattr(core_runs, "store_run",
                            lambda *a, **k: (ran.append(a[3]), store_run(*a, **k))[1])
    elif engine is fit_scipy:
        one_start = fit_scipy._one_start
        monkeypatch.setattr(fit_scipy, "_one_start", lambda *job: (ran.append(job[2]), one_start(*job))[1])
    else:
        run_optimization = sbml_runner.run_optimization

        def recording(*a, indices, **k):
            ran.extend(indices)
            return run_optimization(*a, indices=indices, **k)

        monkeypatch.setattr(sbml_runner, "run_optimization", recording)

    def fit():
        return engine.fit(example_problem, example_problem.theta_start, output_dir=tmp_path, eff=eff, n_starts=3,
                          seed=3, cores=1)

    first = fit()
    assert ran == [0, 1, 2] and first["resumed"] == []
    (gap,) = (tmp_path / engine.RUNS_DIR).glob("*_run_1.json")
    gap.unlink()
    ran.clear()
    again = fit()
    assert ran == [1] and again["resumed"] == [0, 2]
    assert list(again["summary"]["start_id"]) == [0, 1, 2]
    want = first["summary"]["final_objective"].to_numpy(float)
    # NaN (nan_ok): a start that failed fails again
    assert again["summary"]["final_objective"].to_numpy(float) == pytest.approx(want, rel=1e-8, nan_ok=True)
    assert again["best_start_id"] == first["best_start_id"]


@needs_core
def test_a_run_file_of_the_cores_problem_is_sbmlsims_byte_for_byte(example_problem, tmp_path):
    """The same stored run from sbmlsim's ``_store_run`` on sbmlsim's problem and from the engine's writer on the
    core's."""
    from dataclasses import replace

    from scipy.optimize import OptimizeResult
    from sbmlsim.fit.options import RUN_IN_PYTHON, ObjectiveType
    from sbmlsim.fit.runner import _store_run

    prob = example_problem
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    yaml_file, _ref = fit_sbmlsim.write_problem(prob, prob.theta_start, tmp_path, eff=eff)
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim

    _, settings = load_sbmlsim(yaml_file)
    settings = replace(settings, objective=ObjectiveType.POSTERIOR, relative_tolerance=1e-8, absolute_tolerance=1e-8,
                       **fit_sbmlsim.fit_settings(eff))
    problem = fit_scipy._prepared(yaml_file, settings)
    core = fit_scipy._prepared(yaml_file, settings, "core")
    assert core.opid == problem.opid and core.pids == [p.pid for p in problem.parameters]
    x = np.array([p.start_value for p in problem.parameters], dtype=float)
    fit = OptimizeResult(x=x * 1.5, x0=x, cost=12.25, success=np.bool_(True), status=2, message="invented", nfev=7,
                         njev=3, duration=0.5)
    sid = f"{problem.opid}_run_2"
    _store_run(problem=problem, settings=settings, runs_dir=tmp_path / "sbmlsim", fit=fit, trajectory=[], sid=sid,
               run=2, optimizer_of=RUN_IN_PYTHON)
    fit_scipy._store_core_run(core, 2, fit, tmp_path / "core")
    assert (tmp_path / "core" / f"{sid}.json").read_bytes() == (tmp_path / "sbmlsim" / f"{sid}.json").read_bytes()


@needs_core
def test_a_start_out_of_time_is_recorded_as_not_converged(example_problem, tmp_path):
    """``fit_timeout`` is the core's ``max_seconds``: such a start is ``MaxTime``, never a fit."""
    prob = example_problem
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0,
           "options": {**prob.settings.get("options", {}), "fit_timeout": 1e-6}}
    with pytest.raises(RuntimeError, match="All 2 core repeats failed"):
        fit_core.fit(prob, prob.theta_start, output_dir=tmp_path, eff=eff, n_starts=2, seed=3, cores=2)
    runs = fit_sbmlsim.run_table(tmp_path / fit_core.RUNS_DIR)
    assert list(runs["message"]) == ["MaxTime", "MaxTime"] and not runs["success"].any()


@needs_core
def test_differential_evolution_on_the_core_engine_resumes(example_problem, tmp_path, monkeypatch):
    """A DE fit of the core engine from run files to scores: a loose population tolerance ends it after a generation
    (PhosKinTime does not set DE's arguments), and a resume runs exactly the missing run, to the same result."""
    monkeypatch.setattr(fit_sbmlsim, "lsq_options", lambda eff, n=None: {"tol": 1e9})
    prob = example_problem
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0,
           "options": {**prob.settings.get("options", {}), "fit_algorithm": "differential_evolution"}}

    def fit():
        return fit_core.fit(prob, prob.theta_start, output_dir=tmp_path, eff=eff, n_starts=2, seed=3, cores=2)

    first = fit()
    assert first["n_ok"] == 2 and first["summary"]["stop_reason"].str.startswith("core de").all()
    runs = tmp_path / fit_core.RUNS_DIR
    assert list(fit_sbmlsim.run_table(runs)["message"]) == ["PopulationConverged"] * 2
    (gap,) = runs.glob("*_run_1.json")
    gap.unlink()
    again = fit()
    assert again["resumed"] == [0]
    assert again["summary"]["final_objective"].to_numpy(float) == pytest.approx(
        first["summary"]["final_objective"].to_numpy(float), rel=1e-8)
