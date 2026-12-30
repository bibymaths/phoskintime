"""The runner's main fit with SciPy's least squares (fit_engine "scipy", phoskintime.networkmodel.fit.fit_scipy; #109).

On the synthetic network (tests/synthetic_network):

- the run finishes; metadata.json["multistart"] records engine scipy and every start; the starts are sbmlsim runs in
  optimization/scipy_runs and start k begins at sbmlsim's start k;
- optimization/multistart_summary.csv holds PhosKinTime's objective, and scipy's cost differs from it by one constant;
- the best objective is no worse than the sbmlsim engine's (the same problem, Jacobian, starts and tolerances);
- a rerun into the same folder takes every start from optimization/scipy_runs (resumable).

Runs the runner (minutes), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _run(folder, engine, rerun=False):
    return run_networkmodel(folder, cores=4, settings={"n_starts": "4", "fit_engine": f'"{engine}"'},
                            flags=["--seed", "3"], rerun=rerun)


def test_the_runner_fits_with_scipy_as_sbmlsim_does_and_resumes(tmp_path):
    from sbmlsim.fit.result import OptimizationResult

    out, _conf, rc = _run(tmp_path / "scipy", "scipy")
    assert rc == 0, (tmp_path / "scipy" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "scipy" and ms["status"] == "complete" and len(ms["starts"]) == 4
    assert ms["completed"] >= 1 and ms["resumed"] == 0 and ms["versions"]["scipy"]
    assert meta["effective_settings"]["fit_engine"] == "scipy"

    s = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    ok = s[s["success"]]
    offset = (ok["scipy_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset

    ref, _conf, rc = _run(tmp_path / "sbmlsim", "sbmlsim")
    assert rc == 0, (tmp_path / "sbmlsim" / "run.log").read_text()[-3000:]
    fits = {e: OptimizationResult.from_directory(d / "optimization" / f"{e}_runs").df_fits.sort_values("run")
            for e, d in (("scipy", out), ("sbmlsim", ref))}
    x0 = {e: np.vstack(f["x0"].to_numpy()) for e, f in fits.items()}
    assert np.allclose(x0["scipy"], x0["sbmlsim"], rtol=1e-12, atol=0)  # start k is the same point
    best = {e: json.loads((d / "model_spec" / "fit.json").read_text())["objective"]
            for e, d in (("scipy", out), ("sbmlsim", ref))}
    # no worse than sbmlsim from the same starts (on this network, sbmlsim's start 1 uses up its evaluation budget on
    # the way to the lower optimum that scipy reaches from starts 0 and 1)
    assert best["scipy"] <= best["sbmlsim"] * (1 + 1e-6), best

    out2, _, rc2 = _run(tmp_path / "scipy", "scipy", rerun=True)
    assert rc2 == 0, (tmp_path / "scipy" / "run_rerun.log").read_text()[-3000:]
    ms2 = json.loads((out2 / "metadata.json").read_text())["multistart"]
    assert ms2["resumed"] == 4 and ms2["best_start_id"] == ms["best_start_id"]


@pytest.mark.skipif(importlib.util.find_spec("phoskintime_core") is None,
                    reason="phoskintime_core (optional) is not installed")
def test_the_scipy_engine_on_the_cores_problem(tmp_path):
    """``--backend core``: sbmlsim's starts, run files sbmlsim reads, an objective no worse than the sbmlsim engine's
    (1e-6 relative), and a resume that runs exactly a missing start."""
    from sbmlsim.fit.result import OptimizationResult

    def run(folder, engine, backend, rerun=False):
        return run_networkmodel(folder, cores=4, settings={"n_starts": "4", "fit_engine": f'"{engine}"'},
                                flags=["--seed", "3", "--backend", backend], rerun=rerun)

    out, _conf, rc = run(tmp_path / "core", "scipy", "core")
    assert rc == 0, (tmp_path / "core" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "scipy" and ms["status"] == "complete" and len(ms["starts"]) == 4 and ms["resumed"] == 0
    assert meta["backend"]["fit"] == {"core": 4, "sbmlsim": 0, "fallback_reasons": []}

    ref, _conf, rc = run(tmp_path / "sbmlsim", "sbmlsim", "sbmlsim")
    assert rc == 0, (tmp_path / "sbmlsim" / "run.log").read_text()[-3000:]
    x0 = {e: np.vstack(OptimizationResult.from_directory(d / "optimization" / f"{e}_runs").df_fits
                       .sort_values("run")["x0"].to_numpy()) for e, d in (("scipy", out), ("sbmlsim", ref))}
    assert np.allclose(x0["scipy"], x0["sbmlsim"], rtol=1e-12, atol=0)  # start k is the same point
    best = {e: json.loads((d / "model_spec" / "fit.json").read_text())["objective"]
            for e, d in (("scipy", out), ("sbmlsim", ref))}
    assert best["scipy"] <= best["sbmlsim"] + 1e-6 * abs(best["sbmlsim"]), best

    before = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    (gap,) = (out / "optimization" / "scipy_runs").glob("*_run_1.json")
    gap.unlink()
    out, _conf, rc = run(tmp_path / "core", "scipy", "core", rerun=True)
    assert rc == 0, (tmp_path / "core" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["multistart"]["resumed"] == 3 and meta["backend"]["fit"]["core"] == 1
    after = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    assert list(after["start_id"]) == [0, 1, 2, 3]
    assert after["final_objective"].to_numpy() == pytest.approx(before["final_objective"].to_numpy(), rel=1e-8,
                                                                nan_ok=True)


@pytest.mark.skipif(importlib.util.find_spec("phoskintime_core") is None,
                    reason="phoskintime_core (optional) is not installed")
@pytest.mark.parametrize("flags, settings_engine", [((), "core"), (("--backend", "core"), "sbmlsim")],
                         ids=["fit_engine core", "backend core"])
def test_the_core_engine(tmp_path, flags, settings_engine):
    """The core's own optimizer from sbmlsim's starts. Its minima are compared statistically, not start by start: the
    best is no worse than sbmlsim's (1e-6 relative), as many starts reach within 1% of the best as sbmlsim's less one,
    and the median of the starts' objectives is no worse than sbmlsim's by more than 1%. A resume runs exactly a missing
    start."""
    from sbmlsim.fit.result import OptimizationResult

    def run(folder, engine, extra, rerun=False):
        return run_networkmodel(folder, cores=4, settings={"n_starts": "4", "fit_engine": f'"{engine}"'},
                                flags=["--seed", "3", *extra], rerun=rerun)

    out, _conf, rc = run(tmp_path / "core", settings_engine, flags)
    assert rc == 0, (tmp_path / "core" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "core" and ms["status"] == "complete" and len(ms["starts"]) == 4 and ms["resumed"] == 0
    assert ms["versions"]["phoskintime-core"] and ms["completed"] >= 1
    ref, _conf, rc = run(tmp_path / "sbmlsim", "sbmlsim", ("--backend", "sbmlsim"))
    assert rc == 0, (tmp_path / "sbmlsim" / "run.log").read_text()[-3000:]

    def table(folder, engine):
        return OptimizationResult.from_directory(folder / "optimization" / f"{engine}_runs").df_fits.sort_values("run")

    x0 = {e: np.vstack(table(d, e)["x0"].to_numpy()) for e, d in (("core", out), ("sbmlsim", ref))}
    assert np.allclose(x0["core"], x0["sbmlsim"], rtol=1e-12, atol=0)
    s = {e: pd.read_csv(d / "optimization" / "multistart_summary.csv") for e, d in (("core", out), ("sbmlsim", ref))}
    f = {e: t.loc[t["success"], "final_objective"].to_numpy() for e, t in s.items()}
    best = min(f["sbmlsim"])
    assert min(f["core"]) <= best + 1e-6 * abs(best), f
    near = {e: int(np.sum(v <= best + 0.01 * abs(best))) for e, v in f.items()}
    assert near["core"] >= near["sbmlsim"] - 1, f
    assert np.median(f["core"]) <= np.median(f["sbmlsim"]) + 0.01 * abs(best), f

    before = s["core"]
    (gap,) = (out / "optimization" / "core_runs").glob("*_run_1.json")
    gap.unlink()
    out, _conf, rc = run(tmp_path / "core", settings_engine, flags, rerun=True)
    assert rc == 0, (tmp_path / "core" / "run_rerun.log").read_text()[-3000:]
    assert json.loads((out / "metadata.json").read_text())["multistart"]["resumed"] == 3
    after = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    assert list(after["start_id"]) == [0, 1, 2, 3]
    assert after["final_objective"].to_numpy() == pytest.approx(before["final_objective"].to_numpy(), rel=1e-8,
                                                                nan_ok=True)


@pytest.mark.skipif(importlib.util.find_spec("phoskintime_core") is None,
                    reason="phoskintime_core (optional) is not installed")
def test_the_core_engine_runs_differential_evolution(tmp_path):
    """``fit_algorithm = "differential_evolution"`` under ``--backend core``, as sbmlsim's: on the synthetic network
    neither population converges within sbmlsim's 1000 generations, so both engines record MaxIter for every run (which
    fails the fit), at costs within 1e-3 (their random streams differ)."""
    from sbmlsim.fit.result import OptimizationResult

    fits = {}
    for backend, engine in (("core", "core"), ("sbmlsim", "sbmlsim")):
        out, _conf, rc = run_networkmodel(
            tmp_path / backend, cores=8, settings={"n_starts": "2"},
            flags=["--seed", "3", "--backend", backend, "--fit-algorithm", "differential_evolution"])
        meta = json.loads((out / "metadata.json").read_text())
        assert rc != 0 and meta["multistart"]["engine"] == engine
        assert f"All 2 {engine} repeats failed" in meta["multistart"]["error"]
        fits[backend] = OptimizationResult.from_directory(out / "optimization" / f"{engine}_runs").df_fits
    for backend, df in fits.items():
        assert len(df) == 2 and list(df["message"]) == ["MaxIter", "MaxIter"], backend
    assert np.sort(fits["core"]["cost"]) == pytest.approx(np.sort(fits["sbmlsim"]["cost"]), rel=1e-3)
