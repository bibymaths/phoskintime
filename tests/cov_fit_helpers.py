"""Helpers of the tests/test_cov_fit_*.py files: in-process runs of the runner on the synthetic example inputs
(phoskintime.networkmodel.run.example), isolated from the rest of the test session.

``phoskintime.networkmodel.run.config`` reads PHOSKINTIME_NETWORKMODEL_CONFIG once per import and the runner reloads it for its own
config. ``isolated_runtime`` first imports the runtime modules under the repository's config.toml (so that no module
binds a constant of a temporary config) and afterwards restores the environment, the config module, the
parameterisation mode, the log redirections and numpy's global random state.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from phoskintime.networkmodel.run.example import write_inputs
from tests.synthetic_network import write_config

SESSION_CONFIG = os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"]  # tests/conftest.py: the example's grids

ROOT = Path(__file__).resolve().parents[1]
_RUNTIME = ("phoskintime.networkmodel.run.config", "phoskintime.networkmodel.utils", "phoskintime.networkmodel.data.io", "phoskintime.networkmodel.model.params",
            "phoskintime.networkmodel.model.network", "phoskintime.networkmodel.sim.trajectory", "phoskintime.networkmodel.fit.posterior_objective", "phoskintime.networkmodel.fit.problem",
            "phoskintime.networkmodel.run.export", "phoskintime.networkmodel.uncertainty.sensitivity", "phoskintime.networkmodel.run.runner")


@contextlib.contextmanager
def isolated_runtime():  # noqa: D401
    """Run code that selects its own networkmodel config; restore the process state afterwards."""
    from phoskintime.config import logconf
    from phoskintime.networkmodel.model import parameterisation

    saved = dict(os.environ)
    argv, cwd = list(sys.argv), os.getcwd()
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = SESSION_CONFIG
    for name in _RUNTIME:
        importlib.import_module(name)
    mode = parameterisation.get_mode()
    redirects = dict(logconf._LOG_DIR_REDIRECTS)
    rng = np.random.get_state()
    try:
        yield
    finally:
        sys.argv[:] = argv
        os.chdir(cwd)
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = SESSION_CONFIG
        importlib.reload(sys.modules["phoskintime.networkmodel.run.config"])
        os.environ.clear()
        os.environ.update(saved)
        parameterisation.set_mode(mode)
        logconf._LOG_DIR_REDIRECTS.clear()
        logconf._LOG_DIR_REDIRECTS.update(redirects)
        np.random.set_state(rng)
        zeus_module = sys.modules.get("phoskintime.networkmodel.uncertainty.posterior_zeus")
        if zeus_module is not None:
            zeus_module._CACHE.clear()


def small_walk():
    """The profile walk's settings, cut to a few refits (the walk's rules are unchanged)."""
    from phoskintime.networkmodel.uncertainty import profile_walk

    return functools.partial(profile_walk.WalkSettings, max_points=2, max_nfev=25, tolerance=1e-5)


def make_project(folder: Path, *, settings: dict, priors: str | Path = "priors_lognormal.toml", n_starts: int = 2,
                 profile: bool = False, profile_indices: str = "0"):
    """Synthetic inputs and a config with small run settings; returns (paths, config path)."""
    folder = Path(folder)
    paths = write_inputs(folder / "in")
    all_settings = {"output_dir": f'"{(folder / "default_results").as_posix()}"', **settings}
    conf = write_config(folder / "config.toml", n_starts=n_starts, profile=profile, profile_indices=profile_indices,
                        settings=all_settings)
    priors = Path(priors) if Path(priors).is_absolute() else ROOT / "configs" / priors
    text = conf.read_text(encoding="utf-8").replace((ROOT / "configs" / "priors_lognormal.toml").as_posix(), priors.as_posix())
    conf.write_text(text, encoding="utf-8")
    return paths, conf


def runner_argv(paths: dict, conf: Path, out: Path, *flags) -> list[str]:
    return ["phoskintime.networkmodel.run.runner", "--conf", str(conf), "--kinase-net", str(paths["kinase_net"]),
            "--tf-net", str(paths["tf_net"]), "--ms", str(paths["ms"]), "--rna", str(paths["rna"]),
            "--kinopt", str(paths["kinopt"]), "--tfopt", str(paths["tfopt"]), "--output-dir", str(out),
            "--cores", "1", "--seed", "3", *map(str, flags)]


def run_main(paths, conf, out, *flags):
    """``phoskintime.networkmodel.run.runner.main`` in this process (inside ``isolated_runtime``)."""
    from phoskintime.networkmodel.run import runner

    sys.argv[:] = runner_argv(paths, conf, out, *flags)
    runner.main()
    return Path(out)


def assert_core_fit_no_worse_and_a_minimum(out: Path, work: Path, *, n_starts: int, seed: int = 3) -> dict:
    """The cost rule for a finished run's fit (owner approved 2026-12-30): on the run's own objective (its PEtab
    export), from the same starts and at ``fit_tolerance`` 1e-12, phoskintime-core's lowest cost is at most sbmlsim's
    within 1e-6 relative, and it is a local minimum: the Hessian over the parameters off their bounds is positive
    definite and a Newton step would lower the cost by less than 1e-6 of it. Both costs are sbmlsim's
    ``cost_least_square``. The engines' end points are not compared (other optimizers).

    At the looser tolerances of these test runs neither engine stops at a minimum (both stop on the relative change
    of the cost), so the fits are repeated here."""
    from dataclasses import replace

    import numpy as np
    import pytest
    from sbmlsim.fit.options import ObjectiveType

    pytest.importorskip("phoskintime_core")
    from phoskintime_core.backend import load_petab
    from sbmlsim.fit.runner import run_optimization

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim

    problem, settings = load_sbmlsim(out / "problem" / "petab_v2" / "problem.yaml")
    settings = replace(settings, objective=ObjectiveType.POSTERIOR, relative_tolerance=1e-10,
                       absolute_tolerance=1e-10)
    problem.initialize(settings)
    core, _ = load_petab(out / "problem" / "petab_v1")
    core.initialize(settings)
    tight = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12, "max_nfev": 5000}
    starts = problem.start_values(int(n_starts), seed=int(seed))

    runs = work / "sbmlsim_runs"
    runs.mkdir(parents=True)
    run_optimization(problem, settings, size=int(n_starts), seed=int(seed), n_cores=1, runs_dir=runs,
                     show_progress=False, **tight)
    ref = []
    for path in sorted(runs.glob("*_run_*.json")):
        stored = json.loads(path.read_text())
        x = dict(zip([p["pid"] for p in stored["parameters"]], stored["fits"][0]["x"]))
        ref.append(float(problem.cost_least_square(problem.to_scale([x[p.pid] for p in problem.parameters]))))
    assert len(ref) == n_starts

    found = [core.fit_start(s, **tight) for s in starts]
    cost, best = min((float(problem.cost_least_square(core.to_scale(r["x"]))), i) for i, r in enumerate(found))
    assert cost <= min(ref) + 1e-6 * abs(min(ref)), (cost, ref)

    x = np.asarray(core.to_scale(found[best]["x"]), float)
    low, high = (np.asarray(core.to_scale(b), float) for b in core.bounds)

    def gradient(z):
        return core.optimizer_jacobian(z).T @ core.residuals(z)

    g = gradient(x)
    near = 1e-6 * (high - low)
    free = np.flatnonzero(~(((x - low < near) & (g > 0)) | ((high - x < near) & (g < 0))))
    hessian = np.empty((free.size, free.size))
    for column, j in enumerate(free):
        step = np.zeros_like(x)
        step[j] = max(min(1e-4, 0.4 * (x[j] - low[j]), 0.4 * (high[j] - x[j])), 1e-7)
        hessian[:, column] = (gradient(x + step) - gradient(x - step))[free] / (2 * step[j])
    eigenvalues, vectors = np.linalg.eigh((hessian + hessian.T) / 2)
    assert eigenvalues.min() > 0, eigenvalues.min()
    decrease = float(0.5 * np.sum((vectors.T @ g[free]) ** 2 / eigenvalues))
    assert decrease <= 1e-6 * abs(cost), (decrease, cost)
    return {"core": cost, "sbmlsim": min(ref), "sbmlsim_all": ref, "gradient": float(np.linalg.norm(g[free])),
            "eigenvalues": (float(eigenvalues.min()), float(eigenvalues.max())), "newton_decrease": decrease,
            "free": int(free.size), "n": int(x.size)}
