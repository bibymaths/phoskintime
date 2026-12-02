"""Standalone profile-likelihood worker for one parameter.

Run as:
    python -m networkmodel.ProfileWorker \
        --run-dir results/<run> \
        --parameter-index 88 \
        --grid-size 7

Every worker rebuilds the run's data-only problem from ``<run>/model_spec/`` (``networkmodel.problem.load_problem``
with ``prior_off``), which checks the rebuilt data term at θ̂ against the fit's (``model_spec/fit.json``, P2) and
fails the worker on a mismatch.

Data-only (DECISIONS_C1 items 1-2): run once with ``--reference`` first (writes profiles/profile_reference.json),
then once per parameter.

Started by ``run_profile_likelihood_standalone_processes`` (``networkmodel.BayesianInference``). Main entry points:
``run_reference`` (the data-only reference and threshold), ``run_one_parameter_profile`` (the profile walk of one
parameter, see ``networkmodel.profile_walk``) and ``main`` (the command line).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)

import numpy as np
import pandas as pd

from networkmodel.BayesianInference import _param_names
from networkmodel.optimizers import minimize_bounded
from networkmodel.problem import load_problem
from config.logconf import setup_logger


def _write_status(path: Path, status: dict) -> None:
    """Write ``status`` as indented JSON to ``path``, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(status, f, indent=2)


def _cleanup_after_grid_step(*objs) -> None:
    """Release memory after a grid point: clear the JAX caches (errors ignored) and run the garbage collector."""
    for obj in objs:
        try:
            del obj
        except Exception:
            pass

    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass

    gc.collect()


def _softplus(x):
    """Physical value of a raw coordinate (softplus, or exp under parameterisation "log", T1.1)."""
    from networkmodel import parameterisation as P

    return P.to_physical_np(x)


def _softplus_inv(y):
    """Raw coordinate of a physical value (stable inverse softplus, or ln under parameterisation "log", T1.1)."""
    from networkmodel import parameterisation as P

    return P.to_raw_np(y)


PROFILE_COLUMNS = ("parameter_name", "parameter_index", "grid_index", "side", "grid_value", "grid_value_physical",
                   "objective_value", "iterations", "success", "optimizer_status", "convergence_status", "stop_reason",
                   "restarts", "status_before_restart", "failure_reason", "optimized_free_parameters", "data_mode",
                   "active_loss_terms")


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    """PROFILE_COLUMNS first (the order before profile_walk), then any further columns."""
    return df[[c for c in PROFILE_COLUMNS if c in df.columns] + [c for c in df.columns if c not in PROFILE_COLUMNS]]


def empty_profile_frame(param_name: str, idx: int) -> pd.DataFrame:
    """Profile table with no points (empty grid), with the usual columns.

    Args:
        param_name (str): Name of the profiled parameter (not used in the table).
        idx (int): Index of the profiled parameter (not used in the table).

    Returns:
        pd.DataFrame: An empty frame with the ``PROFILE_COLUMNS``; the grid and objective columns are float, success
        is bool.
    """
    df = pd.DataFrame({c: pd.Series(dtype=float if c in ("grid_value", "grid_value_physical", "objective_value")
                                     else object) for c in PROFILE_COLUMNS})
    df["success"] = df["success"].astype(bool)
    return df


def reference_path(output_dir: str | Path) -> Path:
    """Path of the data-only reference file, ``<output_dir>/profiles/profile_reference.json``.

    Args:
        output_dir (str | Path): The run's output folder.

    Returns:
        Path: The reference file path.
    """
    return Path(output_dir) / "profiles" / "profile_reference.json"


def reference_refit(objective, theta_hat, lower, upper, *, fixed_mask, maxiter, tol, optimizer, logger_obj=None):
    """Data-only reference optimum (DECISIONS_C1 item 1): refit from theta-hat (the fitted, penalized optimum) with
    the data-only objective. Returns theta_ref, f_ref, f_at_theta_hat, converged, status, stop_reason, kkt_residual.

    Args:
        objective (Callable): The data-only scalar objective of the raw parameter vector.
        theta_hat (array-like): The start of the refit (raw).
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        fixed_mask (array-like | None): Coordinates held at their ``theta_hat`` values; None frees all.
        maxiter (int): Optimizer iteration limit.
        tol (float): Optimizer tolerance.
        optimizer (str): Optimizer name passed to ``optimizers.minimize_bounded``.
        logger_obj (logging.Logger | None): Logger passed to the optimizer.

    Returns:
        dict: theta_ref (float64 array), f_ref, f_at_theta_hat (the objective at the start), converged, status,
        stop_reason, kkt_residual, restarts, status_before_restart and optimizer (the optimizer label).
    """
    theta_hat = np.asarray(theta_hat, dtype=np.float64)
    fv = theta_hat.copy() if fixed_mask is not None else None
    res = minimize_bounded(objective, theta_hat, np.asarray(lower, dtype=np.float64),
                           np.asarray(upper, dtype=np.float64), maxiter=maxiter, tol=tol, fixed_mask=fixed_mask,
                           fixed_values=fv, optimizer=optimizer, logger_obj=logger_obj)
    from networkmodel.BayesianInference import objective_at

    return {"theta_ref": np.asarray(res.theta, dtype=np.float64), "f_ref": float(res.final_objective),
            "f_at_theta_hat": float(objective_at(objective, theta_hat)), "converged": bool(res.converged),
            "status": res.status, "stop_reason": res.stop_reason, "kkt_residual": float(res.kkt_residual),
            "restarts": int(getattr(res, "restarts", 0)), "status_before_restart": str(getattr(res, "status_before_restart", "")),
            "optimizer": res.label}




def select_reference(records):
    """DECISIONS_C1_FINAL item 2: the best (lowest objective) usable refit; usable = converged (KKT <= 1e-6) or
    near_converged (<= 1e-5, the N26 noise level). None if no start is usable.

    Args:
        records (list[dict]): One record per refit, each with at least "status" and "f" (the objective value).

    Returns:
        dict | None: The record with the lowest finite "f" among those whose status is in
        ``utils.USABLE_STATUSES``, or None.
    """
    from networkmodel.utils import USABLE_STATUSES

    usable = [r for r in records if r["status"] in USABLE_STATUSES and np.isfinite(float(r["f"]))]
    return min(usable, key=lambda r: float(r["f"])) if usable else None


def run_reference(*, run_dir: str | Path, starts_file: str | Path | None = None,
                  out_dir: str | Path | None = None) -> dict:
    """Write <output_dir>/profiles/profile_reference.json: the data-only reference and the profile threshold.

    DECISIONS_C1_FINAL item 2: the data-only objective is refitted from theta-hat and from the best kept multistart
    solutions (model_spec/multistart_solutions.npy, up to 5; duplicates of theta-hat skipped); the best usable
    refit (converged or near_converged) is the reference. No usable refit -> threshold NaN, every label
    'not assessed'.

    The threshold follows the run's observation model (``utils.profile_threshold``); under the option
    ``n_eff_rule = "autocorrelation"`` n_eff is adjusted from the lag-1 autocorrelation of the residuals at the
    reference (N36). Logs go to ``<output_dir>/profile_workers/reference``.

    Args:
        run_dir (str | Path): The run folder (``model_spec/``).
        starts_file (str | Path | None): With a file, refit only from the raw starts it holds (rows of a ``.npy``
            array; refinement round, DECISIONS_C1_REFINE A) instead of theta-hat and the kept multistart solutions.
        out_dir (str | Path | None): Output folder; None: ``run_dir`` (in-run profiles). Post-hoc profiles pass a
            folder outside the run's own files (D2 P6).

    Returns:
        dict: The payload written to ``profile_reference.json`` (f_ref, status, usable, theta_ref, theta_hat,
        parameter_names, n_eff, threshold, rule, the per-start records and related fields).
    """
    from networkmodel.utils import PROFILE_RULE, profile_threshold

    run_dir = Path(run_dir).resolve()
    out_dir = run_dir if out_dir is None else Path(out_dir).resolve()
    work = out_dir / "profile_workers" / "reference"
    work.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_dir=work)
    problem_def = load_problem(run_dir, prior_off=True, log=logger)  # P2: data term at θ̂ is the fit's
    ctx = problem_def.context(work, prior_off=True)
    theta_hat = np.asarray(ctx.theta0, dtype=np.float64)
    starts = [("theta_hat", theta_hat)]
    extra = problem_def.multistart_solutions
    if starts_file is not None:  # DECISIONS_C1_REFINE A: refinement round, only the given starts
        starts = [(f"refine_start{k + 1}", np.asarray(th, dtype=np.float64))
                  for k, th in enumerate(np.atleast_2d(np.load(starts_file)))]
    elif extra is not None:
        for k, th in enumerate(np.atleast_2d(extra)[:5]):
            th = np.asarray(th, dtype=np.float64)
            if th.shape == theta_hat.shape and not any(np.array_equal(th, s[1]) for s in starts):
                starts.append((f"multistart_rank{k + 1}", th))
    fixed = None if ctx.fixed_mask is None else np.asarray(ctx.fixed_mask, bool)
    records, thetas = [], {}
    for label, th0 in starts:
        try:
            r = reference_refit(ctx.objective_fun, th0, ctx.lower, ctx.upper, fixed_mask=fixed, maxiter=ctx.maxiter,
                                tol=ctx.tol, optimizer=ctx.optimizer, logger_obj=logger)
            thetas[label] = r["theta_ref"]
            records.append({"start": label, "f": r["f_ref"], "status": r["status"], "kkt_residual": r["kkt_residual"],
                            "stop_reason": r["stop_reason"], "f_at_start": r["f_at_theta_hat"]})
        except Exception as exc:  # recorded, not hidden
            logger.exception("[ProfileWorker] reference refit from %s failed", label)
            records.append({"start": label, "f": float("nan"), "status": "failed", "kkt_residual": float("nan"),
                            "stop_reason": repr(exc), "f_at_start": float("nan")})
        logger.info("[ProfileWorker] reference start %s: %s", label, records[-1])
    best = select_reference(records)
    n_eff = int(ctx.n_eff or 0)
    names = _param_names(len(ctx.theta0), ctx.parameter_names)
    th_ref = thetas[best["start"]] if best is not None else theta_hat
    # LK-1: the run's observation model sets the threshold rule; n_eff_rule "autocorrelation" (N36) adjusts n_eff
    # from the lag-1 autocorrelation of the residuals at the reference.
    from networkmodel.options import from_run
    from networkmodel.utils import PROFILE_RULE_LIKELIHOOD, n_eff_autocorrelation

    opts = from_run(problem_def.settings)
    problem = getattr(ctx.objective_fun, "__self__", None)
    obs_model = str(getattr(getattr(problem, "sys", None), "observation_model", "linear_fc_mse"))
    n_eff_used, inflation, n_eff_ac = n_eff, 1.0, None
    if opts.get("n_eff_rule") == "autocorrelation" and best is not None and problem is not None:
        tab = problem.residual_table(th_ref)
        series = {m: [g.sort_values("time_index")["residual"].to_numpy()
                      for _, g in df[df["in_likelihood"]].groupby("series", sort=True)] for m, df in tab.items()}
        n_eff_ac = n_eff_autocorrelation(series)
        inflation, n_eff_used = float(n_eff_ac["total"]["inflation"]), float(n_eff_ac["total"]["n_eff"])
        logger.info("[ProfileWorker] n_eff_rule autocorrelation: %s", n_eff_ac)
    from networkmodel.BayesianInference import objective_at

    payload = {
        "f_ref": float(best["f"]) if best is not None else float("nan"),
        "f_at_theta_hat": float(objective_at(ctx.objective_fun, theta_hat)),
        "status": best["status"] if best is not None else "not_usable",
        "usable": best is not None, "converged": best is not None,  # 'converged' kept for older readers
        "reference_start": best["start"] if best is not None else None,
        "stop_reason": best["stop_reason"] if best is not None else "",
        "kkt_residual": float(best["kkt_residual"]) if best is not None else float("nan"),
        "starts": records, "theta_ref": np.asarray(th_ref, float).tolist(), "theta_hat": theta_hat.tolist(),
        "parameter_names": list(names), "n_eff": n_eff,
        "threshold": profile_threshold(f_ref=best["f"], n_eff=n_eff_used, observation_model=obs_model,
                                       inflation=inflation) if best is not None else float("nan"),
        "rule": PROFILE_RULE_LIKELIHOOD if obs_model == "log_fc_gaussian" else PROFILE_RULE,
        "observation_model": obs_model, "n_eff_rule": opts.get("n_eff_rule", "rows"),
        "n_eff_autocorrelation": n_eff_ac, "threshold_inflation": inflation,
        "prior": "off (data-only objective)",
        "note": "reference = best usable (converged or near_converged) data-only refit from theta-hat and the best "
                "kept multistart solutions; threshold NaN when no start is usable: every label is then 'not "
                "assessed'"}
    path = reference_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("[ProfileWorker] Data-only reference: f_ref=%.10g from %s (%s; f at theta-hat %.10g), n_eff=%d, "
                "threshold=%.6g", payload["f_ref"], payload["reference_start"], payload["status"],
                payload["f_at_theta_hat"], n_eff, payload["threshold"])
    return payload


def run_one_parameter_profile(
        *,
        run_dir: str | Path,
        parameter_index: int,
        grid_size: int,
        out_dir: str | Path | None = None,
) -> dict:
    """Data-only profile of one parameter (DECISIONS_C1 items 1-2).

    The prior is off; the centre is the data-only reference (profile_reference.json, written by ``run_reference``).
    Grid: ``utils.profile_grid_physical`` with ceil(grid_size / 2) points per side (at least 4). Each side is walked
    outward from the reference; every refit starts from the last usable (converged or near-converged) point of that
    side (the reference for the first point), with the profiled coordinate fixed at the grid value. Under the option
    ``profile_method = "continuation"`` the walk also uses warm starts and an envelope check (see
    ``networkmodel.profile_walk.walk_profile``).

    Output goes to ``<output_dir>/profile_workers/param_<index:04d>``: ``profile_likelihood_<name>.csv`` (rewritten
    after every grid point, then annotated by ``BayesianInference.annotate_profile``) and ``profile_status.json``.

    Args:
        run_dir (str | Path): The run folder (``model_spec/``).
        parameter_index (int): Index of the profiled parameter in the raw parameter vector.
        grid_size (int): Requested number of grid points (split over the two sides as above).
        out_dir (str | Path | None): Output folder (it holds the reference, ``profiles/profile_reference.json``);
            None: ``run_dir`` (in-run profiles).

    Returns:
        dict: The final status (parameter_index, pid, success, state, failure_reason, result_csv, parameter_name,
        grid_size).

    Raises:
        IndexError: If ``parameter_index`` is outside the parameter vector (recorded in the status, then re-raised).
    """
    from networkmodel.utils import profile_grid_physical

    run_dir = Path(run_dir).resolve()
    base_output_dir = run_dir if out_dir is None else Path(out_dir).resolve()
    param_out = base_output_dir / "profile_workers" / f"param_{int(parameter_index):04d}"
    param_out.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir=param_out)

    status_path = param_out / "profile_status.json"
    status = {
        "parameter_index": int(parameter_index),
        "pid": os.getpid(),
        "success": False,
        "state": "started",
        "failure_reason": "",
        "result_csv": "",
    }
    _write_status(status_path, status)

    try:
        status["state"] = "rebuilding_objective"
        _write_status(status_path, status)

        with open(reference_path(base_output_dir)) as f:
            ref = json.load(f)

        problem_def = load_problem(run_dir, prior_off=True, log=logger)  # P2 check inside
        ctx = problem_def.context(param_out, prior_off=True)

        names = _param_names(len(ctx.theta0), ctx.parameter_names)

        idx = int(parameter_index)
        if idx < 0 or idx >= len(ctx.theta0):
            raise IndexError(
                f"parameter_index={idx} outside valid range 0..{len(ctx.theta0) - 1}"
            )

        param_name = names[idx]

        lower_eff = np.asarray(ctx.lower, dtype=np.float64).copy()
        upper_eff = np.asarray(ctx.upper, dtype=np.float64).copy()

        bad = upper_eff <= lower_eff
        if np.any(bad):
            upper_eff[bad] = lower_eff[bad] + 1e-12

        theta_ref = np.asarray(ref["theta_ref"], dtype=np.float64)
        v_ref = float(_softplus(theta_ref[idx]))
        n_side = max(int(np.ceil(int(grid_size) / 2)), 4)
        below, above = profile_grid_physical(v_ref, float(_softplus(lower_eff[idx])),
                                             float(_softplus(upper_eff[idx])), n_side)

        base_mask = (
            np.zeros_like(ctx.theta0, dtype=bool)
            if ctx.fixed_mask is None
            else np.asarray(ctx.fixed_mask, dtype=bool).copy()
        )
        rows = []

        status["state"] = "running_profile"
        status["parameter_name"] = param_name
        status["grid_size"] = int(len(below) + len(above))
        _write_status(status_path, status)

        logger.info(
            "[ProfileWorker] Data-only profile of parameter index=%d name=%s centre=%.6g points below=%d above=%d",
            idx, param_name, v_ref, len(below), len(above),
        )

        from networkmodel.options import from_run
        from networkmodel.profile_walk import walk_profile

        opts = from_run(problem_def.settings)
        method = str(opts.get("profile_method", "legacy"))

        def _write(partial):
            partial_df = _ordered(pd.DataFrame(partial))
            partial_df["delta_objective"] = partial_df["objective_value"] - float(ref["f_ref"])
            partial_df.to_csv(param_out / f"profile_likelihood_{param_name}.csv", index=False)
            _cleanup_after_grid_step()  # as before: JAX caches and garbage released after every grid point

        grids = {side: [float(np.clip(_softplus_inv(v), lower_eff[idx], upper_eff[idx])) for v in pts]
                 for side, pts in (("below", below), ("above", above))}
        rows = walk_profile(
            ctx.objective_fun, lower_eff, upper_eff, base_mask, idx, theta_ref, grids, method=method,
            theta_hat=np.asarray(ref["theta_hat"], dtype=np.float64), f_ref=float(ref["f_ref"]),
            threshold=float(ref.get("threshold", float("nan"))),
            stop_after=int(opts.get("profile_stop_after", 2)) if method == "continuation" else 0,
            optimizer=ctx.optimizer, maxiter=ctx.maxiter, tol=ctx.tol, to_physical=lambda v: float(_softplus(v)),
            row_extra={"parameter_name": param_name, "parameter_index": idx, "data_mode": ctx.mode.data_mode,
                       "active_loss_terms": ",".join(ctx.mode.active_loss_terms)},
            on_point=_write, logger=logger)
        # the physical grid values as requested (not re-derived from the clipped raw value)
        phys_grid = {("below", k): float(v) for k, v in enumerate(below)}
        phys_grid.update({("above", k): float(v) for k, v in enumerate(above)})
        n_below = len(below)
        for r in rows:
            k = r["grid_index"] if r["side"] == "below" else r["grid_index"] - n_below
            r["grid_value_physical"] = phys_grid.get((r["side"], k), r["grid_value_physical"])

        # A parameter whose box is a point (masked, zero data influence) or whose reference sits on both bounds has
        # no grid: an empty profile, labelled "not assessed" downstream.
        result_df = _ordered(pd.DataFrame(rows)) if rows else empty_profile_frame(param_name, idx)
        result_df["delta_objective"] = result_df["objective_value"] - float(ref["f_ref"])

        from networkmodel.BayesianInference import annotate_profile

        result_df = annotate_profile(result_df, theta_ref_raw=float(theta_ref[idx]), f_ref=float(ref["f_ref"]),
                                     theta_hat_raw=float(np.asarray(ref["theta_hat"])[idx]),
                                     maxiter=ctx.maxiter)

        result_csv = param_out / f"profile_likelihood_{param_name}.csv"
        result_df.to_csv(result_csv, index=False)

        status.update(
            {
                "success": True,
                "state": "complete",
                "failure_reason": "",
                "result_csv": str(result_csv),
            }
        )
        _write_status(status_path, status)

        logger.info(
            "[ProfileWorker] Complete parameter index=%d name=%s result=%s",
            idx,
            param_name,
            result_csv,
        )

        return status

    except Exception as exc:
        status.update(
            {
                "success": False,
                "state": "failed",
                "failure_reason": repr(exc),
                "result_csv": "",
            }
        )
        _write_status(status_path, status)
        raise


def main() -> None:
    """Command-line entry point: ``--reference`` runs ``run_reference``, otherwise ``run_one_parameter_profile``.

    Arguments: ``--run-dir`` (required), ``--parameter-index`` (required without ``--reference``),
    ``--grid-size`` (default 10), ``--reference``, ``--starts-file`` (with ``--reference`` only) and ``--out-dir``
    (output folder; default the run folder).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="the run folder (its model_spec/)")
    parser.add_argument("--parameter-index", type=int, default=-1)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--reference", action="store_true",
                        help="compute the data-only reference optimum and threshold (run before the parameters)")
    parser.add_argument("--starts-file", default=None,
                        help="with --reference: refit only from these raw starts (.npy rows; refinement round)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: the run folder; post-hoc profiles write outside the run)")
    args = parser.parse_args()

    if args.reference:
        run_reference(run_dir=args.run_dir, starts_file=args.starts_file, out_dir=args.out_dir)
        return
    if args.parameter_index < 0:
        parser.error("--parameter-index is required without --reference")
    run_one_parameter_profile(
        run_dir=args.run_dir,
        parameter_index=args.parameter_index,
        grid_size=args.grid_size,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
