"""The profile walk of one parameter (LK-1 profile fix, KNOWN_ISSUES N30), independent of files and processes.

``walk_profile`` refits the objective with the profiled coordinate fixed at each grid value, side by side outward
from the reference:

- method "legacy" (DECISIONS_C1 items 1-2): each refit starts from the last usable point of its side (the reference
  for the first point).
- method "continuation" (LK-1): as legacy, and also warm starts from the fitted optimum θ̂_fit and the data-only
  reference θ_ref (each with the profiled coordinate set to the grid value): the one with the lower starting objective
  is refitted too when it starts below the continuation refit's end point, and the lower end point is kept. After both
  sides an envelope check refits every point whose neighbour's solution (profiled coordinate moved to this point)
  starts lower than this point ended (two passes at most). A side stops after ``stop_after`` consecutive usable points
  at or above the threshold (0 = never).

A profile is a minimum over the other parameters, so a lower end point is always the better estimate of it; the warm
starts and the envelope check only remove under-optimised points (N30: the fit's own θ̂ certified profile values the
legacy walk missed).
"""
from __future__ import annotations

import json
from typing import Callable

import numpy as np

USABLE = ("converged", "near_converged")
ENVELOPE_TOL = 1e-5  # the N26 noise level (utils.REFERENCE_BEAT_TOL)


def _with(theta, idx, value):
    """A float64 copy of ``theta`` with coordinate ``idx`` set to ``value``."""
    out = np.asarray(theta, dtype=np.float64).copy()
    out[idx] = value
    return out


def walk_profile(objective: Callable, lower, upper, base_mask, idx: int, theta_ref, grids: dict, *, method="legacy",
                 theta_hat=None, f_ref=float("nan"), threshold=float("nan"), stop_after: int = 0,
                 optimizer="lbfgsb", maxiter=20000, tol=1e-6, to_physical=None, row_extra: dict | None = None,
                 on_point: Callable | None = None, logger=None) -> list[dict]:
    """Rows (dicts) of the profile of coordinate ``idx``.

    ``grids``: {"below": raw values, "above": raw values}, each ordered outward from the reference. ``to_physical``:
    raw → physical value for the rows (default identity). ``on_point(rows)`` is called after every refit (partial
    output). Each row: side, grid_index, grid_value (raw), grid_value_physical, objective_value, convergence_status,
    stop_reason, iterations, success, optimizer_status, restarts, status_before_restart, failure_reason,
    optimized_free_parameters (JSON), start_candidate, accepted, and envelope_refit for envelope replacements.

    Every refit calls ``optimizers.minimize_bounded`` with ``base_mask`` plus coordinate ``idx`` held fixed. A refit
    that raises is recorded as a row with convergence_status "failed" and objective_value inf.

    Args:
        objective (Callable): The scalar objective of the raw parameter vector.
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        base_mask (array-like): Boolean mask of coordinates held fixed in every refit (besides ``idx``).
        idx (int): Index of the profiled coordinate.
        theta_ref (array-like): The reference vector; each side's first refit starts from it.
        grids (dict): {"below": raw values, "above": raw values}, each ordered outward from the reference.
        method (str): "legacy" or "continuation" (see the module docstring).
        theta_hat (array-like | None): The fitted optimum used as a warm start by "continuation"; None means
            ``theta_ref``.
        f_ref (float): Reference objective value for the stopping rule.
        threshold (float): Objective increase above ``f_ref`` counted as "above the threshold".
        stop_after (int): Stop a side after this many consecutive usable points above the threshold (0 = never).
        optimizer (str): Optimizer name passed to ``minimize_bounded``.
        maxiter (int): Iteration limit per refit.
        tol (float): Optimizer tolerance per refit.
        to_physical (Callable | None): Raw → physical value for the rows (default identity).
        row_extra (dict | None): Extra columns copied into every row.
        on_point (Callable | None): Called as ``on_point(rows)`` after every point and after each envelope pass.
        logger (logging.Logger | None): Logger for failures and side stops.

    Returns:
        list[dict]: One row per grid point, below side first, then above.

    Raises:
        ValueError: If ``method`` is not "legacy" or "continuation".
    """
    from networkmodel.BayesianInference import objective_at
    from networkmodel.optimizers import minimize_bounded

    if method not in ("legacy", "continuation"):
        raise ValueError(f"profile_method must be 'legacy' or 'continuation', got {method!r}")
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    base_mask = np.asarray(base_mask, dtype=bool)
    theta_ref = np.asarray(theta_ref, dtype=np.float64)
    theta_hat = theta_ref if theta_hat is None else np.asarray(theta_hat, dtype=np.float64)
    phys = to_physical or (lambda v: float(v))
    extra = dict(row_extra or {})
    rows: list[dict] = []
    solutions: dict[int, np.ndarray] = {}

    def refit(start_vec, gv, side, gi, label):
        """Refit from ``start_vec`` with coordinate ``idx`` fixed at ``gv``; return (row, theta or None)."""
        mask = base_mask.copy()
        mask[idx] = True
        values = _with(start_vec, idx, gv)
        try:
            res = minimize_bounded(objective, values, lower, upper, maxiter=maxiter, tol=tol, fixed_mask=mask,
                                   fixed_values=values, optimizer=optimizer, logger_obj=logger)
            row = {**extra, "grid_index": gi, "side": side, "grid_value": float(gv),
                   "grid_value_physical": phys(gv), "objective_value": float(res.final_objective),
                   "iterations": int(res.iterations), "success": True, "optimizer_status": res.label,
                   "convergence_status": res.status, "stop_reason": res.stop_reason,
                   "restarts": int(getattr(res, "restarts", 0)),
                   "status_before_restart": str(getattr(res, "status_before_restart", "")), "failure_reason": "",
                   "optimized_free_parameters": json.dumps(np.asarray(res.theta, dtype=float).tolist()),
                   "start_candidate": label, "accepted": bool(getattr(res, "accepted", False))}
            return row, np.asarray(res.theta, dtype=np.float64)
        except Exception as exc:  # recorded, not hidden
            if logger is not None:
                logger.exception("[Profile] refit failed at grid %d value %.8g", gi, gv)
            return {**extra, "grid_index": gi, "side": side, "grid_value": float(gv), "grid_value_physical": phys(gv),
                    "objective_value": np.inf, "iterations": -1, "success": False, "optimizer_status": "failed",
                    "convergence_status": "failed", "stop_reason": "", "failure_reason": repr(exc),
                    "optimized_free_parameters": "[]", "start_candidate": label}, None

    def usable(row):
        """True when the row converged (or nearly) with a finite objective value."""
        return row["convergence_status"] in USABLE and np.isfinite(row["objective_value"])

    gi = 0
    for side in ("below", "above"):
        start = theta_ref.copy()
        run_above = 0
        for gv in grids.get(side, []):
            row, theta = refit(start, gv, side, gi, "continuation")
            if method == "continuation":
                cands = {"theta_hat": theta_hat, "theta_ref": theta_ref}
                vals = {k: objective_at(objective, _with(v, idx, gv)) for k, v in cands.items()}
                best = min(vals, key=lambda k: vals[k] if np.isfinite(vals[k]) else np.inf)
                if np.isfinite(vals[best]) and (not np.isfinite(row["objective_value"])
                                                or vals[best] < row["objective_value"] - ENVELOPE_TOL):
                    row2, theta2 = refit(cands[best], gv, side, gi, best)
                    if theta2 is not None and (theta is None or row2["objective_value"] < row["objective_value"]):
                        row, theta = row2, theta2
            rows.append(row)
            if theta is not None and usable(row):
                start = theta.copy()
                solutions[gi] = theta.copy()
                hit = np.isfinite(threshold) and np.isfinite(f_ref) and row["objective_value"] - f_ref >= threshold
                run_above = run_above + 1 if hit else 0
            if on_point is not None:
                on_point(rows)
            gi += 1
            if stop_after and run_above >= stop_after:
                if logger is not None:
                    logger.info("[Profile] side %s: %d consecutive points above the threshold; side stopped", side,
                                run_above)
                break

    if method == "continuation" and rows:
        for _pass in range(2):
            changed = False
            for side in ("below", "above"):
                pos = [k for k, r in enumerate(rows) if r["side"] == side]
                for j, k in enumerate(pos):
                    r = rows[k]
                    best_v, best_th = np.inf, None
                    for jj in (j - 1, j + 1):
                        if 0 <= jj < len(pos) and rows[pos[jj]]["grid_index"] in solutions:
                            cand = _with(solutions[rows[pos[jj]]["grid_index"]], idx, r["grid_value"])
                            v = objective_at(objective, cand)
                            if np.isfinite(v) and v < best_v:
                                best_v, best_th = v, cand
                    if best_th is not None and best_v < float(r["objective_value"]) - ENVELOPE_TOL:
                        new, th = refit(best_th, r["grid_value"], side, r["grid_index"], "envelope")
                        if th is not None and new["objective_value"] < float(r["objective_value"]):
                            new["envelope_refit"] = True
                            rows[k] = new
                            if usable(new):
                                solutions[r["grid_index"]] = th
                            changed = True
            if on_point is not None:
                on_point(rows)
            if not changed:
                break
    return rows
