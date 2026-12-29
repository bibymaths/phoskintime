"""A fit resumed from a runs folder with a gap: a start is identified by the index in its run file's name
(``<id>_run_<k>.json``), not by its position among the files that are there."""
from __future__ import annotations

import pytest

from phoskintime.networkmodel.fit import fit_sbmlsim, fit_scipy
from phoskintime.networkmodel.run import api
from tests.cov_fit_helpers import isolated_runtime


@pytest.fixture(scope="module")
def example_problem(tmp_path_factory):
    base = tmp_path_factory.mktemp("fit_resume")
    with isolated_runtime():
        conf = api.write_example(base / "project", n_starts=3, cores=1)
        yield api.problem(conf, work_dir=base / "work")


@pytest.mark.parametrize("engine", [fit_sbmlsim, fit_scipy], ids=["sbmlsim", "scipy"])
def test_a_resume_runs_exactly_the_missing_starts(example_problem, engine, tmp_path, monkeypatch):
    from sbmlsim.fit import runner as sbml_runner

    prob = example_problem
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    ran = []
    if engine is fit_scipy:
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
