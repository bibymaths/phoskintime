"""Bounded optimizers for the networkmodel fit behind one protocol (KNOWN_ISSUES O01).

``minimize_bounded(objective, theta0, lower, upper, fixed_mask=None, fixed_values=None, optimizer=..., ...)``
takes a scalar JAX objective of the raw (softplus-space) parameter vector, a raw start vector, raw box bounds and an
optional fixed mask, and returns an :class:`OptimizerResult` with the optimized raw vector, status, stop reason,
iteration and evaluation counts, the final objective, the KKT residual (projected-gradient norm) and the active set.

Optimizers (``[networkmodel] optimizer``):

- ``"projected_gradient"`` (default): jaxopt.ProjectedGradient through ``backend.optimize_scalar_objective``,
  unchanged (same call, same settings). Stopping: jaxopt's error <= ``tol`` or ``maxiter`` iterations (the
  iteration limit, ``max_iter``). Evaluation counts are not exposed by jaxopt: reported as None ("not measured").
- ``"lbfgsb"``: ``scipy.optimize.minimize(method="L-BFGS-B")`` with the raw box bounds, value and gradient from a
  jitted ``jax.value_and_grad`` (float64). Only the free coordinates are optimized; fixed coordinates keep exactly
  their fixed values. Stopping: scipy's ``ftol`` (relative reduction of f), ``gtol`` (= pgtol: max |projected
  gradient component|; the intended stop), ``ftol`` near machine precision, ``maxiter``, ``maxfun``. Status
  "converged" requires KKT residual <= pgtol and no non-finite value or gradient during the run, whichever scipy
  criterion stopped it.

The fit's numerics (objective, bounds, transform, start, fixed mask) are not changed by either optimizer.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

OPTIMIZERS = ("projected_gradient", "lbfgsb")
OPTIMIZER_LABELS = {"projected_gradient": "jaxopt.ProjectedGradient", "lbfgsb": "scipy.optimize.minimize L-BFGS-B"}

# L-BFGS-B stopping criteria (defaults; overridable by [networkmodel] lbfgsb_maxiter / lbfgsb_maxfun / lbfgsb_ftol /
# lbfgsb_pgtol / lbfgsb_maxcor / lbfgsb_maxls). maxiter is set high so that the fit stops on a tolerance, not the cap.
# The intended stop is pgtol (max |projected gradient component| <= 1e-6). ftol is set near machine precision
# (1e-15, scipy factr ~4.5): with ftol 1e-10, 2 of 15 B4-B6 benchmark fits stopped on ftol after 81-85 iterations at a
# KKT residual of ~3e-3 to 6e-3 although f still decreased smoothly along the projected gradient (.opt P1 benchmark).
# Status "converged" requires KKT residual <= pgtol whichever scipy criterion stopped the run (O01 review M1).
LBFGSB_DEFAULTS = {"maxiter": 15000, "maxfun": 30000, "ftol": 1e-15, "pgtol": 1e-6, "maxcor": 10, "maxls": 20,
                   # N26 2b (owner DECISIONS_M2): fresh restarts from a near_converged stop (0 = off); recorded with
                   # the criteria so a run documents its policy.
                   "restart_on_stall": 1}

# Coordinates within this relative distance of a bound (|theta - b| <= ACTIVE_TOL * (1 + |b|)) are in the active set.
ACTIVE_TOL = 1e-12


@dataclass
class OptimizerResult:
    """Result of one bounded optimization (raw parameter space)."""

    theta: np.ndarray
    optimizer: str
    label: str
    status: str  # "converged" | "near_converged" | "not_converged" (convergence_class)
    stop_reason: str
    iterations: int
    n_fun_evals: int | None  # None: not measured (jaxopt does not expose it)
    n_grad_evals: int | None
    final_objective: float
    kkt_residual: float  # ||clip(theta - g, l, u) - theta||_inf over the free coordinates
    proj_grad_norm: float  # 2-norm of the projected gradient over the free coordinates
    active_lower: list = field(default_factory=list)
    active_upper: list = field(default_factory=list)
    criteria: dict = field(default_factory=dict)
    wall_time_s: float = float("nan")
    state: Any = None  # the jaxopt state (projected_gradient) or scipy OptimizeResult (lbfgsb)
    restarts: int = 0  # N26(b): fresh L-BFGS-B restarts from a near_converged stop (0 or 1)
    status_before_restart: str = ""
    kkt_before_restart: float = float("nan")

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    def summary(self) -> dict:
        """JSON-serialisable summary (no theta, no state)."""
        d = asdict(self)
        for k in ("theta", "state"):
            d.pop(k, None)
        d["active_set_size"] = len(self.active_lower) + len(self.active_upper)
        return d


# P3 decision 6: a run that stops with pgtol < KKT residual <= NEAR_CONVERGED_KKT (and only finite evaluations) is
# "near_converged"; above it, "not_converged". "converged" keeps its meaning (KKT residual <= pgtol / tol reached).
NEAR_CONVERGED_KKT = 1e-5


def convergence_class(status: str, kkt_residual: float, stop_reason: str = "", pgtol: float = 1e-6) -> str:
    """Owner's classes (P3 decision 6) by the KKT residual of a run with only finite evaluations:
    converged (KKT <= pgtol, or the optimizer's own convergence), near_converged (pgtol < KKT <= NEAR_CONVERGED_KKT),
    not_converged (otherwise)."""
    if status == "converged":
        return "converged"
    kkt = float(kkt_residual)
    if not np.isfinite(kkt) or "non-finite" in str(stop_reason):
        return "not_converged"
    if kkt <= pgtol:
        return "converged"
    if kkt <= NEAR_CONVERGED_KKT:
        return "near_converged"
    return "not_converged"


_VG_CACHE: dict = {}


def _cache_key(objective):
    """Identity of an objective; a bound method (problem.objective is a new object at every attribute access) is
    identified by (function, instance), so repeated fits of one problem share one compiled value-and-gradient."""
    func, inst = getattr(objective, "__func__", None), getattr(objective, "__self__", None)
    return (func, id(inst)) if func is not None and inst is not None else (objective, None)


def _value_and_grad(objective):
    """jit(value_and_grad(objective)), cached per objective so repeated fits (multistart, profiles) compile once."""
    import jax

    key = _cache_key(objective)
    hit = _VG_CACHE.get(key)
    inst = getattr(objective, "__self__", None)
    if hit is not None and (hit[0] is objective or (inst is not None and hit[0] is inst)):
        return hit[1]
    vg = jax.jit(jax.value_and_grad(objective))
    _VG_CACHE[key] = (inst if inst is not None and key[1] is not None else objective, vg)
    return vg


def kkt_diagnostics(objective, theta, lower, upper, fixed_mask=None, grad=None):
    """KKT residual, projected-gradient norm and active set of a box-constrained point.

    Over the free coordinates: KKT residual = max |clip(theta - g, l, u) - theta|; projected gradient = g in the
    interior, min(g, 0) at the lower bound, max(g, 0) at the upper bound.
    """
    theta = np.asarray(theta, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if grad is None:
        _, grad = _value_and_grad(objective)(theta)
    g = np.asarray(grad, dtype=np.float64)
    free = np.ones(theta.size, bool) if fixed_mask is None else ~np.asarray(fixed_mask, bool)
    free = free & (lower != upper)  # a degenerate box (l == u, e.g. a zero-influence mask) is fixed, not active
    at_lo = free & (np.abs(theta - lower) <= ACTIVE_TOL * (1.0 + np.abs(lower)))
    at_hi = free & (np.abs(theta - upper) <= ACTIVE_TOL * (1.0 + np.abs(upper))) & ~at_lo
    pg = np.where(at_lo, np.minimum(g, 0.0), np.where(at_hi, np.maximum(g, 0.0), g))
    pg = np.where(lower == upper, 0.0, pg)[free]  # a degenerate box (l == u) leaves no feasible direction
    step = (np.clip(theta - g, lower, upper) - theta)[free]
    kkt = float(np.max(np.abs(step))) if step.size else 0.0
    return {"kkt_residual": kkt, "proj_grad_norm": float(np.linalg.norm(pg)),
            "active_lower": [int(i) for i in np.flatnonzero(at_lo)],
            "active_upper": [int(i) for i in np.flatnonzero(at_hi)]}


def lbfgsb_criteria(**overrides) -> dict:
    """The L-BFGS-B stopping criteria in force: LBFGSB_DEFAULTS, then [networkmodel] lbfgsb_* config keys, then
    explicit overrides (None = keep)."""
    crit = dict(LBFGSB_DEFAULTS)
    try:
        import networkmodel.config as nmc

        crit.update({k: v for k, v in getattr(nmc, "LBFGSB_CRITERIA", {}).items() if v is not None})
    except Exception:  # pragma: no cover - config not importable in isolation
        pass
    crit.update({k: v for k, v in overrides.items() if v is not None})
    return crit


def criteria_record(optimizer: str, *, maxiter: int = 0, options: dict | None = None) -> dict:
    """The stopping criteria of ``optimizer`` as recorded in metadata.json effective_settings ("optimizer_criteria")."""
    name = str(optimizer).strip().lower()
    if name == "projected_gradient":
        return {"optimizer": "projected_gradient", "maxiter": int(maxiter), "tol": 1e-6,
                "tol_meaning": "jaxopt ProjectedGradient error (norm of the projected-gradient step) <= tol"}
    if name == "lbfgsb":
        return {"optimizer": "lbfgsb", **lbfgsb_criteria()}
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")


def _run_projected_gradient(objective, theta0, lower, upper, fixed_mask, fixed_values, maxiter, tol, logger_obj):
    from networkmodel.backend import optimize_scalar_objective

    t0 = time.perf_counter()
    params, state, value = optimize_scalar_objective(objective, theta0, lower, upper, maxiter=maxiter, tol=tol,
                                                     fixed_mask=fixed_mask, fixed_values=fixed_values,
                                                     logger_obj=logger_obj)
    wall = time.perf_counter() - t0
    it = int(getattr(state, "iter_num", -1))
    err = float(getattr(state, "error", np.nan))
    if np.isfinite(err) and err <= tol:
        status, reason = "converged", f"tolerance reached: jaxopt error {err:.3g} <= tol {tol:g} after {it} iterations"
    else:
        status = "not_converged"
        reason = (f"iteration limit reached: {it} of maxiter {maxiter} iterations, jaxopt error {err:.3g} > tol {tol:g}"
                  if it >= maxiter else f"stopped after {it} iterations with jaxopt error {err:.3g} (tol {tol:g})")
    return params, state, float(value), status, reason, it, None, None, wall, {
        "optimizer": "projected_gradient", "maxiter": int(maxiter), "tol": float(tol),
        "tol_meaning": "jaxopt ProjectedGradient error (norm of the projected-gradient step) <= tol",
        "stepsize": "backtracking line search (stepsize=0.0), maxls=30, FISTA acceleration"}


def _run_lbfgsb(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, logger_obj):
    from scipy.optimize import minimize

    from networkmodel.backend import ensure_jax_float64, project_bounds

    ensure_jax_float64()
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    base = np.asarray(project_bounds(theta0, lower, upper, fixed_mask, fixed_values), dtype=np.float64)
    free = np.ones(base.size, bool) if fixed_mask is None else ~np.asarray(fixed_mask, bool)
    vg = _value_and_grad(objective)
    counts = {"nfev": 0, "nonfinite": 0, "nonfinite_grad": 0}

    def fg(z):
        x = base.copy()
        x[free] = z
        v, g = vg(x)
        v = float(v)
        g = np.asarray(g, dtype=np.float64)[free]
        counts["nfev"] += 1
        if not np.isfinite(v):
            counts["nonfinite"] += 1
        if not np.all(np.isfinite(g)):
            counts["nonfinite_grad"] += 1
        return v, g

    t0 = time.perf_counter()
    res = minimize(fg, base[free], jac=True, method="L-BFGS-B", bounds=list(zip(lower[free], upper[free])),
                   options={"maxiter": int(crit["maxiter"]), "maxfun": int(crit["maxfun"]), "ftol": float(crit["ftol"]),
                            "gtol": float(crit["pgtol"]), "maxcor": int(crit["maxcor"]), "maxls": int(crit["maxls"])})
    wall = time.perf_counter() - t0
    theta = base.copy()
    theta[free] = np.clip(np.asarray(res.x, dtype=np.float64), lower[free], upper[free])
    msg = res.message.decode() if isinstance(res.message, bytes) else str(res.message)
    v_end, g_end = vg(theta)
    value = float(v_end)
    kkt = kkt_diagnostics(objective, theta, lower, upper, fixed_mask, grad=g_end)["kkt_residual"]
    pgtol = float(crit["pgtol"])
    clean = counts["nonfinite"] == 0 and counts["nonfinite_grad"] == 0 and np.isfinite(kkt)
    # Converged only at a first-order point: KKT residual <= pgtol, whichever scipy criterion (pgtol or ftol) stopped.
    converged = bool(res.success) and "CONVERGENCE" in msg.upper() and clean and kkt <= pgtol
    reason = f"{msg} (nit {int(res.nit)}, nfev {counts['nfev']}); KKT residual {kkt:.3g} {'<=' if kkt <= pgtol else '>'} pgtol {pgtol:g}"
    if counts["nonfinite"]:
        reason += f"; {counts['nonfinite']} non-finite objective evaluation(s)"
    if counts["nonfinite_grad"]:
        reason += f"; {counts['nonfinite_grad']} non-finite gradient evaluation(s)"
    return theta, res, value, "converged" if converged else "not_converged", reason, int(res.nit), \
        counts["nfev"], counts["nfev"], wall, {"optimizer": "lbfgsb", **{k: crit[k] for k in LBFGSB_DEFAULTS},
                                               "ftol_meaning": "(f_k - f_k+1)/max(|f_k|, |f_k+1|, 1) <= ftol",
                                               "pgtol_meaning": "max_i |projected gradient_i| <= pgtol",
                                               "gradient": "jax.jit(jax.value_and_grad(objective)), float64"}


def minimize_bounded(objective, theta0, lower, upper, *, fixed_mask=None, fixed_values=None,
                     optimizer: str = "projected_gradient", maxiter: int = 20000, tol: float = 1e-6,
                     lbfgsb_options: dict | None = None, logger_obj=None, diagnostics: bool = True,
                     restart_on_stall: bool | None = None) -> OptimizerResult:
    """Minimize ``objective`` over the raw box [lower, upper] with the selected optimizer (see module docstring).

    N26(b) (owner DECISIONS_M2 2b): an L-BFGS-B run that ends ``near_converged`` (a line-search stall near the
    optimum) is restarted ONCE with a fresh L-BFGS-B (new memory) from its end point; the lower objective is kept,
    counts and wall time are summed, and the status/KKT before the restart are recorded. ``near_converged`` keeps its
    meaning (optimizer stall) when the restart stalls too.

    ``maxiter``/``tol`` are the ProjectedGradient iteration limit and tolerance; ``lbfgsb_options`` overrides the
    L-BFGS-B criteria (keys of LBFGSB_DEFAULTS). ``diagnostics=False`` skips the KKT/active-set evaluation (one extra
    value-and-gradient call) and reports NaN / empty sets.
    """
    import logging

    log = logger_obj or logging.getLogger(__name__)
    name = str(optimizer).strip().lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")
    if fixed_mask is not None and fixed_values is None:
        raise ValueError("fixed_values is required with fixed_mask.")
    if name == "projected_gradient":
        out = _run_projected_gradient(objective, theta0, lower, upper, fixed_mask, fixed_values, maxiter, tol, log)
    else:
        crit = lbfgsb_criteria(**(lbfgsb_options or {}))
        log.info("[Optimizer] Selected optimizer backend: %s (%s)", OPTIMIZER_LABELS[name], crit)
        out = _run_lbfgsb(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, log)
    theta, state, value, status, reason, it, nfev, ngev, wall, criteria = out
    theta = np.asarray(theta, dtype=np.float64)
    if not np.isfinite(value):
        raise RuntimeError(f"{OPTIMIZER_LABELS[name]} failed: non-finite final objective {value}")
    diag = {"kkt_residual": float("nan"), "proj_grad_norm": float("nan"), "active_lower": [], "active_upper": []}
    if diagnostics:
        try:
            diag = kkt_diagnostics(objective, theta, lower, upper, fixed_mask)
        except Exception as exc:  # reported, not hidden: the fit itself succeeded (O01 review R3)
            log.warning("[Optimizer] KKT diagnostics failed after the fit: %s", exc)
            reason = f"{reason}; KKT diagnostics failed: {exc}"
    pgtol = float(criteria.get("pgtol", LBFGSB_DEFAULTS["pgtol"])) if isinstance(criteria, dict) else 1e-6
    new_status = convergence_class(status, diag["kkt_residual"], reason, pgtol=pgtol)
    if new_status != status:
        reason = f"{reason}; classed {new_status} by KKT residual {diag['kkt_residual']:.3g} (pgtol {pgtol:g}, " \
                 f"near-converged limit {NEAR_CONVERGED_KKT:g})"
        status = new_status
    restarts, status_before, kkt_before = 0, "", float("nan")
    if name == "lbfgsb":
        do_restart = bool(crit.get("restart_on_stall", 1)) if restart_on_stall is None else bool(restart_on_stall)
        criteria = {**criteria, "restart_on_stall": int(do_restart)}
    else:
        do_restart = False
    if do_restart and status == "near_converged":
        status_before, kkt_before, restarts = status, float(diag["kkt_residual"]), 1
        log.info("[Optimizer] near_converged stop (KKT %.3g): one fresh L-BFGS-B restart from the stall point",
                 kkt_before)
        try:
            th2, st2, val2, status2, reason2, it2, nfev2, ngev2, wall2, _ = _run_lbfgsb(
                objective, theta, lower, upper, fixed_mask, fixed_values, crit, log)
        except Exception as exc:  # review M3: a failed restart must not lose the stall result
            log.warning("[Optimizer] restart from stall failed: %s; keeping the stall point", exc)
            th2 = None
            reason = f"{reason}; restart failed ({exc}): kept the stall point"
        if th2 is not None:
            it, wall = it + it2, wall + wall2
            nfev = None if nfev is None or nfev2 is None else nfev + nfev2
            ngev = None if ngev is None or ngev2 is None else ngev + ngev2
        if th2 is None:
            pass
        elif np.isfinite(val2) and val2 <= value:
            th2 = np.asarray(th2, dtype=np.float64)
            diag2 = {"kkt_residual": float("nan"), "proj_grad_norm": float("nan"), "active_lower": [],
                     "active_upper": []}
            if diagnostics:
                try:
                    diag2 = kkt_diagnostics(objective, th2, lower, upper, fixed_mask)
                except Exception as exc:
                    log.warning("[Optimizer] KKT diagnostics failed after the restart: %s", exc)
                    reason2 = f"{reason2}; KKT diagnostics failed: {exc}"
            status2 = convergence_class(status2, diag2["kkt_residual"], reason2, pgtol=pgtol)
            rank = {"converged": 0, "near_converged": 1, "not_converged": 2}
            if rank.get(status2, 2) > rank[status]:  # review M5: a worse class does not replace the stall point
                reason = (f"{reason}; restart from stall reached objective {val2:.10g} but a worse class "
                          f"({status2}: {reason2}): kept the stall point")
            else:
                theta, state, value, diag, status = th2, st2, val2, diag2, status2
                reason = (f"{reason}; restart from stall (fresh L-BFGS-B): {reason2}; KKT {diag['kkt_residual']:.3g} "
                          f"-> status {status}")
        else:
            reason = (f"{reason}; restart from stall gave objective {val2:.10g} (> {value:.10g}): kept the stall "
                      f"point")
    result = OptimizerResult(theta=theta, optimizer=name, label=OPTIMIZER_LABELS[name], status=status,
                             stop_reason=reason, iterations=it, n_fun_evals=nfev, n_grad_evals=ngev,
                             final_objective=value, criteria=criteria, wall_time_s=wall, state=state,
                             restarts=restarts, status_before_restart=status_before, kkt_before_restart=kkt_before,
                             **diag)
    log.info("[Optimizer] %s: status=%s; %s; objective=%.10g; KKT residual=%.3g; active set %d (lower %d, upper %d)",
             result.label, status, reason, value, result.kkt_residual, len(result.active_lower) +
             len(result.active_upper), len(result.active_lower), len(result.active_upper))
    return result
