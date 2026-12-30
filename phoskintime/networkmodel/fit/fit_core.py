"""The main fit with phoskintime-core's multistart least squares (``fit_engine = "core"``; optional package).

The problem is the run's PEtab export as for the other engines (``fit_sbmlsim.write_problem``), read by the core
(``sim.core_runtime.fit_problem``): residuals, exact forward sensitivities and cost as sbmlsim's problem has them, fitted
by the core's trust region reflective ``ptrf`` (not sbmlsim's optimizer, so the minima of a start can differ).
With ``fit_algorithm = "differential_evolution"`` each start is a run of the core's differential evolution with
sbmlsim's settings (its own random streams: other points than sbmlsim's), from no start value and polished by ``ptrf``.

1. the start values are sbmlsim's (``OptimizationProblem.start_values``: the run's seed and ``fit_sampling``), so start k
   of every engine is the same point;
2. the starts run on ``cores`` threads in one process (``fit_serial``: one), a batch of that many at a time; each batch
   is written when it finishes, as sbmlsim's run files (``optimization/core_runs/<opid>_run_<k>.json``), so a rerun runs
   only the missing starts;
3. ``ftol``/``xtol``/``gtol``/``max_nfev`` are the run's (``fit_sbmlsim.lsq_options``), ``fit_timeout`` bounds the wall
   time of each start (a start out of time is ``MaxTime``, not converged);
4. ``fit_sbmlsim.score_repeats`` scores them with PhosKinTime's objective.

With ``backend = "core"`` the runner takes this engine for ``fit_engine = "sbmlsim"`` where it can.

Entry point: ``fit``.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/fitting/)
"""
from __future__ import annotations

import time
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from phoskintime.config.logconf import setup_logger
from phoskintime.networkmodel.fit import fit_sbmlsim as fs

logger = setup_logger()

PETAB_V1, PETAB_V2 = fs.PETAB_V1, fs.PETAB_V2
RUNS_DIR = "optimization/core_runs"
ENGINE = "core"


class CoreRefused(RuntimeError):
    """phoskintime-core refuses the run's PEtab problem, its settings or its run files (before any start ran)."""


def unsupported(problem_def, eff: dict) -> list[str]:
    """What the run asks for that this engine cannot do; empty if it can fit the run."""
    from phoskintime.networkmodel.run.options import from_run

    why = fs.unsupported(problem_def, eff)
    opts = from_run(eff)
    if find_spec("phoskintime_core") is None:
        why.append("fit_engine = \"core\" needs the optional package phoskintime-core, which is not installed")
    loss = str(opts.get("fit_loss", "linear"))
    if loss != "linear":
        why.append(f"fit_loss = {loss!r} with fit_engine = \"core\" (only linear)")
    prior = problem_def.prior
    if prior is not None and (getattr(prior, "n_hyper", 0) or getattr(prior, "laplacian", None)):
        why.append("correlated priors (pooled fixed_tau or a network Laplacian) with fit_engine = \"core\" (the run "
                   "files of a correlated prior are not written)")
    return why


def fit(problem_def, theta_start, *, output_dir: Path, eff: dict, n_starts: int, seed: int, cores: int,
        rtol: float | None = None, atol: float | None = None) -> dict:
    """Fit the run's problem with the core's least squares and record it as PhosKinTime's multistart (module docstring).

    Args and returns as ``fit_sbmlsim.fit``; ``cores`` are the threads of the starts.

    Raises:
        CoreRefused: The core cannot take the problem; no start ran.
        RuntimeError: If no start succeeded.
    """
    from sbmlsim.events import emit
    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.run.options import from_run

    out = Path(output_dir)
    yaml_file, ref = fs.write_problem(problem_def, theta_start, out, eff=eff)
    problem, settings = load_sbmlsim(yaml_file)
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    if rtol is None or atol is None:
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem_def)  # the problem's own settings (issue #115)
        rtol = float(rc.ODE_REL_TOL) if rtol is None else rtol
        atol = float(rc.ODE_ABS_TOL) if atol is None else atol
    settings = replace(settings, objective=objective, relative_tolerance=float(rtol), absolute_tolerance=float(atol),
                       **fs.fit_settings(eff))
    problem.initialize(settings)
    try:
        from phoskintime_core import runs as core_runs
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError
        from phoskintime_core.petab_import import Unsupported

        from phoskintime.networkmodel.sim.core_runtime import fit_problem
    except ImportError as exc:
        raise CoreRefused(f"phoskintime_core is not importable ({exc})") from exc
    try:
        core = fit_problem(out / PETAB_V1, settings)
        core_runs.problem_records(core)
    except (UnsupportedError, InvalidError, InputError, Unsupported) as exc:
        raise CoreRefused(f"the core refuses the problem: {exc}") from exc

    opts = from_run(eff)
    run = fs.run_options(eff)
    de = run["algorithm"].name == "DIFFERENTIAL_EVOLUTION"  # it draws its own points: no start values
    starts = None if de else problem.start_values(int(n_starts), sampling=run["sampling"], seed=int(seed))
    optimizer = "de" if de else "ptrf"
    lsq = fs.lsq_options(eff, len(problem.parameters))
    timeout = float(opts.get("fit_timeout", 0.0) or 0.0)
    if timeout > 0.0:
        lsq["max_seconds"] = timeout
    runs = out / RUNS_DIR
    runs.mkdir(parents=True, exist_ok=True)
    done_before = set()
    if any(runs.glob("*_run_*.json")):
        done_before = {int(r) for r in fs.run_table(runs)["run"]}
    missing = [k for k in range(int(n_starts)) if k not in done_before]
    serial = bool(opts.get("fit_serial", False))
    workers = 1 if serial else max(1, min(int(cores), len(missing) or 1))
    de_threads = 1 if serial else max(1, int(cores))  # a differential evolution's members run on threads too
    t0 = time.perf_counter()
    if missing:
        logger.info("[Fit] core: %d starts (%d taken from %s), %s, %d threads; %s, ftol/xtol/gtol %s, max_nfev %s.",
                    len(missing), len(done_before), runs, objective.value, de_threads if de else workers, optimizer,
                    lsq.get("ftol", "the core's"), lsq.get("max_nfev", "the core's"))
    for i in range(0, len(missing), workers):
        batch = missing[i:i + workers]
        if de:  # run k draws from the seed's stream k: a resumed fit's runs are those of the whole one
            res = core.fit(algorithm=run["algorithm"], size=int(n_starts), seed=int(seed), indices=batch,
                           threads=de_threads, **lsq)
        else:
            res = core.fit(np.array([starts[k] for k in batch], dtype=float), threads=len(batch), **lsq)
        for k, row in zip(batch, res["starts"]):
            emit("fit.repeat", opid=core.opid, run=k)
            core_runs.store_run(core, row, runs, k, options=res["options"])
    df = fs.run_table(runs).sort_values("run").reset_index(drop=True)
    runtime = time.perf_counter() - t0
    repeats = [{"start_id": int(r["run"]), "values": {c: r[c] for c in df.columns}, "cost": float(r["cost"]),
                "success": bool(r.get("success", True)), "runtime_seconds": float(r.get("duration", float("nan"))),
                "stop_reason": f"core {optimizer}: {r['message']}" if str(r.get("message", "") or "")
                else f"core {optimizer}",
                # MaxIter of differential evolution is its generation limit, not the evaluation budget (as sbmlsim's)
                "budget_exhausted": str(r.get("message", "") or "").startswith(
                    "MaxEvaluations" if de else ("MaxEvaluations", "MaxIter"))}
               for _, r in df.iterrows()]
    scored = fs.score_repeats(problem_def, repeats, seed=int(seed), output_dir=out, engine=ENGINE, runs_dir=runs)
    logger.info("[Fit] core: %d/%d starts succeeded in %.1f s; best start %d, objective %.10g.",
                scored["n_ok"], len(scored["summary"]), runtime, scored["best_start_id"], scored["best_objective"])
    from importlib.metadata import version

    return {**scored, "selection_rule": "lowest PhosKinTime objective", "parallel": f"{de_threads if de else workers} threads",
            "resumed": sorted(done_before), "objective": objective.value, "petab": str(yaml_file),
            "reference": ref, "runs_dir": str(runs), "tolerances": {"relative": float(rtol), "absolute": float(atol)},
            "evaluation_budget": {"max_evaluations": fs.evaluation_budget(eff, len(problem.parameters)),
                                  "estimated_parameters": len(problem.parameters),
                                  "rule": "fit_max_evaluations if set, else fit_evaluations_per_parameter x the "
                                          "estimated parameters"},
            "versions": {**fs._versions(), "phoskintime-core": version("phoskintime-core")}}
