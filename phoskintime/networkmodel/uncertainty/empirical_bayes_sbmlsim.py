"""Empirical-Bayes prior pooling around sbmlsim fits (PHASE_FINAL_ADD7 item 6: the outer loop of
``phoskintime.networkmodel.uncertainty.empirical_bayes`` with sbmlsim as the inner fit and sbmlsim's Laplace approximation as the variance
step; the JAX Hessian code is not used).

The outer loop, the M-step (``pool_update``: μ = mean of ln θ over the pool, τ from the members' ln θ and their
posterior variances under the ln τ hyperprior), the stop rule and the flags are ``phoskintime.networkmodel.uncertainty.empirical_bayes``'s.
The inner step at pool values (μ, τ):

1. the run's PEtab problem with the pools' priors set to (μ, τ) (``Prior.with_pool_values``), written in the
   ℓ = ln θ form (``exchange.petab.export_problem(log_parameters=True)``);
2. one sbmlsim fit started at the previous optimum (warm start; the first from the "none" fit);
3. sbmlsim's Laplace covariance of ℓ at that optimum (``posterior_sbmlsim.rank_tolerance``); a member's variance in
   the M-step's units is 2κ·Cov (penalty mode, κ = one pseudo-observation) or Cov (likelihood mode), and a member at
   a bound has none.

The "none" fit (independent prior) is the baseline of the reported shifts and the warm start of iteration 1, as in
``fit_pools``. Prior modes: "penalty" with aggregation "sum" and one pseudo-observation, or "likelihood" with strength
1 (the M-step assumes the members' prior is N(μ, τ²) in likelihood units).

Under ``backend = "core"`` the inner fit is phoskintime-core's least squares (run files as sbmlsim's) and the variance
step its Fisher information and Laplace posterior (``posterior_sbmlsim.laplace_at``).

Entry point: ``fit_pools_sbmlsim`` (returns what ``empirical_bayes.fit_pools`` returns).

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/uncertainty/)
"""
from __future__ import annotations

import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from phoskintime.networkmodel.uncertainty.empirical_bayes import (CONSECUTIVE, MAX_ITER, S_TAU, TAU0, TAU_MIN, TOL, EmpiricalBayesError, _flags,
                                          run_empirical_bayes)

AT_BOUND_RTOL = 1e-8


def _kappa(prior) -> float:
    """Variance factor of the M-step: 2κ in penalty mode (κ = one pseudo-observation), 1 in likelihood mode."""
    if prior.mode == "likelihood":
        if not math.isclose(float(prior.strength), 1.0, rel_tol=1e-12):
            raise EmpiricalBayesError("empirical_bayes in mode 'likelihood' needs strength 1 (one pseudo-observation)")
        return 1.0
    kappa = (prior.calibration or {}).get("kappa_1")
    if prior.mode != "penalty" or prior.aggregation != "sum" or kappa is None:
        raise EmpiricalBayesError("pooling = 'empirical_bayes' needs mode 'likelihood', or mode 'penalty' with "
                                  "aggregation 'sum' and strength 'pseudo_observation' in the priors file")
    if not math.isclose(float(prior.strength), float(kappa), rel_tol=1e-12):
        raise EmpiricalBayesError(f"empirical_bayes needs pseudo_observations = 1 in the priors file (prior strength "
                                  f"{prior.strength:.6g}, one pseudo-observation weighs {float(kappa):.6g})")
    return 2.0 * float(kappa)


def _fit_and_laplace(problem_def, prior, theta_start, folder: Path, *, eff, cores, rtol, atol, laplace: bool,
                     engines: set | None = None):
    """One sbmlsim fit of the problem with ``prior``, started at raw ``theta_start``; with ``laplace`` also the
    Laplace covariance of ℓ at its optimum. Returns (raw θ, PhosKinTime objective, {ℓ id: index}, covariance).
    ``engines`` collects who computed the fit and the variances ("core" under ``backend = "core"``, "sbmlsim")."""
    import pandas as pd
    from sbmlsim.fit.options import ObjectiveType, SamplingType
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.fit.runner import run_optimization

    from phoskintime.networkmodel.exchange.petab import convert, export_problem, load_sbmlsim
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector
    from phoskintime.networkmodel.run.options import from_run
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import laplace_at

    if folder.exists():
        shutil.rmtree(folder)
    problem_def.set_prior(prior)
    export_problem(problem_def, np.asarray(theta_start, float), folder / "v1", eff=eff, label=str(folder),
                   log_parameters=True)
    yaml_file = convert(folder / "v1", folder / "v2")

    changes = {"objective": ObjectiveType.POSTERIOR, "relative_tolerance": float(rtol),
               "absolute_tolerance": float(atol)}
    table = pd.read_csv(folder / "v1" / "parameters.tsv", sep="\t").set_index("parameterId")
    problem, settings = load_sbmlsim(yaml_file)
    settings = replace(settings, **changes)
    core = None
    if str(from_run(eff or {}).get("backend", "sbmlsim")) == "core":
        from phoskintime.networkmodel.sim import core_runtime

        core = core_runtime.backend_problem(folder / "v1", settings, "empirical_bayes", records=True)
        if core is not None:
            problem = core
    for p in problem.parameters:  # warm start: the nominal values are θ_start
        p.start_value = float(table.loc[p.pid, "nominalValue"])
    from phoskintime.networkmodel.fit.fit_sbmlsim import lsq_options

    lsq = lsq_options(eff, len(problem.parameters))
    if core is not None:
        from phoskintime_core import runs as core_runs

        res = core.fit(np.array([[p.start_value for p in core.parameters]], dtype=float), **lsq)
        row = res["starts"][0]
        if not math.isfinite(float(row["cost"])):  # a failed solve is never a fallback
            raise RuntimeError(f"phoskintime-core: the fit failed: {row.get('message', '')}")
        core_runs.store_run(core, row, folder / "runs", 0, options=res["options"])
    else:
        run_optimization(problem, settings, size=1, seed=0, n_cores=int(cores), show_progress=False,
                         runs_dir=folder / "runs", sampling=SamplingType.START, **lsq)
    used = "core" if core is not None else "sbmlsim"
    if engines is not None:
        engines.add(used)
    row = OptimizationResult.from_directory(folder / "runs").df_fits.sort_values("cost").iloc[0]
    values = {p.pid: float(row[p.pid]) for p in problem.parameters}
    theta = _raw_vector(problem_def, values)
    objective = float(problem_def.value(theta))
    if not laplace:
        if core is not None:
            core_runtime.fit_used(1, "empirical_bayes")
        return theta, objective, {}, None
    post, _, _, _, engine = laplace_at(yaml_file, folder / "v1", values, "eb", changes, table, cores, problem=core,
                                       area="empirical_bayes", core=core is not None)
    if engines is not None:
        engines.add(engine)
    return theta, objective, {pid: j for j, pid in enumerate(post.pids)}, np.asarray(post.covariance, float)


def fit_pools_sbmlsim(problem_def, *, theta0, output_dir, eff: dict, cores: int = 1, rtol: float | None = None,
                      atol: float | None = None, logger=None, max_iter: int | None = None, on_iteration=None,
                      acceleration: str | None = None, tol: float | None = None) -> dict:
    """The empirical-Bayes outer loop with sbmlsim fits (see the module docstring).

    Args:
        problem_def: The finalised ``phoskintime.networkmodel.fit.problem.Problem`` (its prior has "empirical_bayes" pools; the prior
            is replaced during the loop and left at the final pool values).
        theta0 (array-like): Start of the "none" fit (raw).
        output_dir (str | Path): The run folder (work files under ``empirical_bayes/``).
        eff (dict): The run's effective settings.
        cores (int): Threads of sbmlsim-core.
        rtol (float | None): Integration tolerances (default: the run's ``[networkmodel.solver]``).
        atol (float | None): Absolute tolerance.
        logger (logging.Logger | None): Progress logger.
        max_iter (int | None): Maximum outer iterations (inner fits); None: the run's ``empirical_bayes_max_iter``.
        acceleration (str | None): "none" or "squarem"; None: the run's ``empirical_bayes_acceleration``.
        tol (float | None): The stop rule's tolerance; None: the run's ``empirical_bayes_tol``.
        on_iteration (Callable | None): Progress callback with the record so far (status "running").

    Returns:
        dict: ``prior`` (pools at the final μ, τ), ``theta`` (last inner optimum), ``theta_none``, ``record``.

    Raises:
        EmpiricalBayesError: Unsupported prior settings, a failed loop (``record`` attached), or τ at the floor.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map_of

    if rtol is None or atol is None:
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem_def)  # the problem's own settings (issue #115)
        ODE_ABS_TOL, ODE_REL_TOL = rc.ODE_ABS_TOL, rc.ODE_REL_TOL

        rtol = float(ODE_REL_TOL) if rtol is None else rtol
        atol = float(ODE_ABS_TOL) if atol is None else atol
    prior = problem_def.prior
    factor = _kappa(prior)
    work = Path(output_dir) / "empirical_bayes"
    work.mkdir(parents=True, exist_ok=True)
    pools = prior.pools("empirical_bayes")
    names = [r["parameter"] for r in prior.rows]
    nm = name_map_of(problem_def)
    lower = np.asarray(problem_def.lower, float)
    upper = np.asarray(problem_def.upper, float)
    engines: set = set()  # who computed the inner fits and variances
    kw = {"eff": eff, "cores": cores, "rtol": rtol, "atol": atol, "engines": engines}

    def ln_theta(raw):
        return np.log(np.asarray(P.to_physical_np(np.asarray(raw, float)), float))

    if max_iter is None or acceleration is None or tol is None:  # the run's options (under effective_settings.options)
        from phoskintime.networkmodel.run.options import from_run

        opts = from_run(eff or {})
        if max_iter is None:
            max_iter = int(opts.get("empirical_bayes_max_iter") or MAX_ITER)
        if acceleration is None:
            acceleration = str(opts.get("empirical_bayes_acceleration") or "none")
        if tol is None:
            tol = float(opts.get("empirical_bayes_tol") or TOL)
    t0 = time.perf_counter()
    theta_none, f_none, _, _ = _fit_and_laplace(problem_def, prior.independent(), theta0, work / "none", laplace=False,
                                                **kw)
    wall_none = time.perf_counter() - t0
    counter = {"it": 0}

    def inner(values, theta_start):
        counter["it"] += 1
        begin = time.perf_counter()
        theta, objective, index, cov = _fit_and_laplace(
            problem_def, prior.with_pool_values(values, iteration=counter["it"]), theta_start,
            work / f"iter_{counter['it']:02d}", laplace=True, **kw)
        at_bound = ((theta - lower <= AT_BOUND_RTOL * (1.0 + np.abs(lower)))
                    | (upper - theta <= AT_BOUND_RTOL * (1.0 + np.abs(upper))))
        ln = ln_theta(theta)
        out = {"theta": theta, "objective": objective, "ln_members": {}, "V": {}, "ln_bounds": {}}
        for g, ks in pools.items():
            out["ln_members"][g] = ln[np.asarray(ks)]
            # the members' bounds on ln θ: their pooled prior is truncated there (pool_update)
            if all("lower" in prior.rows[k] and "upper" in prior.rows[k] for k in ks):
                out["ln_bounds"][g] = (np.log([float(prior.rows[k]["lower"]) for k in ks]),
                                       np.log([float(prior.rows[k]["upper"]) for k in ks]))
            V = []
            for k in ks:
                j = index.get(f"ln_{nm[names[k]]}")
                V.append(np.nan if at_bound[k] or j is None else factor * float(cov[j, j]))
            out["V"][g] = np.asarray(V, float)
        members = [k for ks in pools.values() for k in ks]
        out["terms"] = {"members_at_bound": [names[k] for k in members if at_bound[k]],
                        "wall_s": time.perf_counter() - begin}
        return out

    def _engine():
        return "+".join(sorted(engines)) or "sbmlsim"

    record = {"variance_method": f"{_engine()} Laplace (Gauss-Newton precision + prior Hessian)",
              "tau_hyperprior": f"ln tau ~ N(ln {TAU0:g}, {S_TAU:g}^2), MAP in ln tau", "tau_min": TAU_MIN,
              "mu_update": "unweighted mean of ln theta over the pool", "variance_factor": factor,
              "engine": _engine(), "acceleration": acceleration, "tol": float(tol), "none_objective": float(f_none), "none_wall_s": wall_none}
    history = []

    def _flat(entries):
        for entry in entries:
            entry.update(entry.pop("terms", {}))
        return entries

    def _engines():  # as computed so far
        record.update(engine=_engine(), variance_method=f"{_engine()} Laplace (Gauss-Newton precision + prior "
                                                        "Hessian)")

    def _progress(entries):
        _engines()
        if on_iteration is not None:
            on_iteration({**record, "status": "running", "converged": False, "iterations": len(entries),
                          "history": [dict(e) for e in entries]})

    try:
        res = run_empirical_bayes(prior.initial_pool_values(), inner, theta0=theta_none, logger=logger,
                                  history=history, max_iter=max_iter, on_iteration=_progress,
                                  acceleration=acceleration, tol=tol)
    except Exception as exc:
        error = exc if isinstance(exc, EmpiricalBayesError) else EmpiricalBayesError(f"empirical_bayes failed: {exc}")
        _engines()
        error.record = {**record, "status": "empirical_bayes_failed", "error": str(exc), "iterations": len(history),
                        "history": _flat(history)}
        problem_def.set_prior(prior)
        raise error from exc
    _flat(res["history"])
    _engines()
    ln_final, ln_none = ln_theta(res["theta"]), ln_theta(theta_none)
    shifts = {names[k]: float(ln_final[k] - ln_none[k]) for ks in pools.values() for k in ks}
    flags = _flags(res["status"], res["history"], max_iter)
    record.update(status=res["status"], converged=res["status"] == "converged", flags=flags,
                  stop_rule=f"relative change of mu and tau < {TOL:g} in {CONSECUTIVE} consecutive iterations, at most "
                            f"{max_iter}", iterations=res["iterations"], history=res["history"],
                  shift_note="shift in ln theta of the last outer-loop optimum vs the \"none\" fit",
                  pools={g: {"mu": res["values"][g][0], "tau": res["values"][g][1],
                             "members": [names[k] for k in ks],
                             "shift_vs_none": {names[k]: shifts[names[k]] for k in ks}}
                         for g, ks in pools.items()})
    final = prior.with_pool_values(res["values"], iteration=res["iterations"], shifts=shifts, flags=flags)
    problem_def.set_prior(final)
    if res["status"] == "empirical_bayes_floor":
        error = EmpiricalBayesError(f"empirical_bayes_floor: tau reached tau_min = {TAU_MIN} "
                                    f"({ {g: v[1] for g, v in res['values'].items()} }); not a result")
        error.record = record
        raise error
    return {"prior": final, "theta": res["theta"], "theta_none": theta_none, "record": record}
