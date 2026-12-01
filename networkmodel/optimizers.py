"""Bounded optimizers for the networkmodel fit behind one protocol (KNOWN_ISSUES O01).

``minimize_bounded(objective, theta0, lower, upper, fixed_mask=None, fixed_values=None, optimizer=..., ...)``
takes a scalar JAX objective of the raw (softplus-space) parameter vector, a raw start vector, raw box bounds and an
optional fixed mask, and returns an ``OptimizerResult`` with the optimized raw vector, status, stop reason,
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

- ``"scipy-slsqp"`` (final phase, A4; as KinOpt 0.11.0 and TFOpt 0.2.0): ``scipy.optimize.minimize(method="SLSQP")``
  with the exact gradient from the jitted ``jax.value_and_grad`` (never finite differences), the raw box as hard bounds
  (networkmodel has no equality constraints), ``ftol`` = slsqp_ftol (1e-12) and ``maxiter`` = slsqp_maxiter (20000).
  Only the free coordinates are optimized (fixed ones, and degenerate boxes l = u, keep their values).

Every result carries the KinOpt/TFOpt acceptance record: ``success`` (the optimizer's own convergence flag),
``max_residual`` (largest bound violation of the end point before it is clipped into the box), the KKT verdict
(``kkt_box``: stationarity max|g − μ_l + μ_u| / max(1, ‖g‖∞) ≤ kkt_stationarity_tol (1e-5), primal feasibility ≤ 1e-10,
dual feasibility ≤ 1e-10, complementary slackness ≤ 1e-8, over the free coordinates; bound multipliers from the active
set, a bound is active within 1e-10 in the raw coordinate) and ``accepted`` = success and max_residual ≤ 1e-10 and KKT
passed. With scipy-slsqp the multistart keeps the accepted start with the lowest objective (KinOpt's rule); the other
optimizers keep their selection (lowest objective) and only record the verdict.

The fit's numerics (objective, bounds, transform, start, fixed mask) are not changed by any optimizer.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

OPTIMIZERS = ("projected_gradient", "lbfgsb", "scipy-slsqp")
OPTIMIZER_LABELS = {"projected_gradient": "jaxopt.ProjectedGradient", "lbfgsb": "scipy.optimize.minimize L-BFGS-B",
                    "scipy-slsqp": "scipy.optimize.minimize SLSQP (exact JAX gradient)"}

# scipy-slsqp criteria (as KinOpt 0.11.0: SLSQP_MAXITER 20000, SLSQP_FTOL 1e-12); [networkmodel] slsqp_maxiter,
# slsqp_ftol override them.
SLSQP_DEFAULTS = {"maxiter": 20000, "ftol": 1e-12}
# Acceptance of a start (KinOpt/TFOpt): bound residual at most ACCEPT_RESIDUAL and the KKT verdict passed.
ACCEPT_RESIDUAL = 1e-10
# KKT tolerances (kinopt.optimality.kkt_diagnostics DEFAULT_TOLERANCES; stationarity relative to max(1, ||g||_inf)).
KKT_TOLERANCES = {"stationarity": 1e-5, "primal feasibility": 1e-10, "dual feasibility": 1e-10,
                  "complementary slackness": 1e-8}
KKT_ACTIVE_TOL = 1e-10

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
    """Result of one bounded optimization (raw parameter space).

    Attributes:
        theta (np.ndarray): The optimized raw parameter vector.
        optimizer (str): Optimizer name (one of ``OPTIMIZERS``).
        label (str): Human-readable optimizer label (``OPTIMIZER_LABELS``).
        status (str): "converged", "near_converged" or "not_converged" (``convergence_class``).
        stop_reason (str): Why the run stopped, with the counts and any restart or KKT note.
        iterations (int): Iterations (summed over a restart).
        n_fun_evals (int | None): Objective evaluations; None when not measured (jaxopt).
        n_grad_evals (int | None): Gradient evaluations; None when not measured.
        final_objective (float): Objective value at ``theta``.
        kkt_residual (float): ``||clip(theta - g, l, u) - theta||_inf`` over the free coordinates (NaN without
            diagnostics).
        proj_grad_norm (float): 2-norm of the projected gradient over the free coordinates.
        active_lower (list): Indices at their lower bound.
        active_upper (list): Indices at their upper bound.
        criteria (dict): The stopping criteria in force.
        wall_time_s (float): Wall time in seconds.
        state (Any): The jaxopt state (projected_gradient) or the scipy ``OptimizeResult``.
        restarts (int): Fresh L-BFGS-B restarts from a near_converged stop (0 or 1; N26(b)).
        status_before_restart (str): The status before the restart ("" without one).
        kkt_before_restart (float): The KKT residual before the restart (NaN without one).
        success (bool): The optimizer's own convergence flag.
        max_residual (float): Largest bound violation of the end point before clipping.
        kkt_stationarity (float): The stationarity residual of ``kkt_box``.
        kkt_passed (bool): Whether every KKT condition of ``kkt_box`` passed.
        accepted (bool): success and max_residual <= ``ACCEPT_RESIDUAL`` and KKT passed.
        kkt (dict): The full ``kkt_box`` record.
    """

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
    # KinOpt/TFOpt acceptance record (A4): the optimizer's own convergence flag, the bound residual, the KKT verdict
    success: bool = False
    max_residual: float = float("nan")
    kkt_stationarity: float = float("nan")
    kkt_passed: bool = False
    accepted: bool = False
    kkt: dict = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        """True when ``status`` is "converged"."""
        return self.status == "converged"

    def summary(self) -> dict:
        """JSON-serialisable summary (no theta, no state).

        Returns:
            dict: All fields except theta and state, plus ``active_set_size``.
        """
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
    not_converged (otherwise).

    Args:
        status (str): The optimizer's own status; "converged" is kept.
        kkt_residual (float): KKT residual of the end point.
        stop_reason (str): The stop reason; one containing "non-finite" gives "not_converged".
        pgtol (float): Tolerance of the "converged" class.

    Returns:
        str: "converged", "near_converged" or "not_converged".
    """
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
    """jit(value_and_grad(objective)), cached per objective so repeated fits (multistart, profiles) compile once.

    Args:
        objective (Callable): Scalar JAX objective of the raw parameter vector.

    Returns:
        Callable: θ → (value, gradient).
    """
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

    A coordinate with a degenerate box (lower == upper) counts as fixed. A bound is active when the coordinate lies
    within ``ACTIVE_TOL * (1 + |bound|)`` of it.

    Args:
        objective (Callable): Scalar JAX objective (used only when ``grad`` is None).
        theta (array-like): The point (raw).
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        fixed_mask (array-like | None): Fixed coordinates, excluded from the diagnostics.
        grad (array-like | None): The gradient at ``theta``, if already known.

    Returns:
        dict: kkt_residual, proj_grad_norm (2-norm), active_lower and active_upper (index lists).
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
    """The L-BFGS-B stopping criteria in force: LBFGSB_DEFAULTS, then ``[networkmodel]`` lbfgsb_* config keys, then
    explicit overrides (None = keep).

    Args:
        **overrides: Criteria keys of ``LBFGSB_DEFAULTS`` and their values.

    Returns:
        dict: The criteria.
    """
    crit = dict(LBFGSB_DEFAULTS)
    try:
        import networkmodel.config as nmc

        crit.update({k: v for k, v in getattr(nmc, "LBFGSB_CRITERIA", {}).items() if v is not None})
    except Exception:  # pragma: no cover - config not importable in isolation
        pass
    crit.update({k: v for k, v in overrides.items() if v is not None})
    return crit


def slsqp_criteria(options: dict | None = None) -> dict:
    """scipy-slsqp criteria in force: SLSQP_DEFAULTS, then the options (slsqp_maxiter, slsqp_ftol,
    kkt_stationarity_tol) from ``options`` or, when None, from the loaded config (``[networkmodel]``).

    Args:
        options (dict | None): Option values; None reads ``networkmodel.config.OPTIONS``.

    Returns:
        dict: maxiter, ftol, kkt_stationarity_tol, accept_residual and descriptive entries (ftol_meaning, gradient).
    """
    if options is None:
        try:
            import networkmodel.config as nmc

            options = dict(getattr(nmc, "OPTIONS", {}) or {})
        except Exception:  # pragma: no cover - config not importable in isolation
            options = {}
    return {"maxiter": int(options.get("slsqp_maxiter", SLSQP_DEFAULTS["maxiter"])),
            "ftol": float(options.get("slsqp_ftol", SLSQP_DEFAULTS["ftol"])),
            "kkt_stationarity_tol": float(options.get("kkt_stationarity_tol", KKT_TOLERANCES["stationarity"])),
            "accept_residual": ACCEPT_RESIDUAL,
            "ftol_meaning": "SciPy SLSQP: stop when the objective changes by less than ftol",
            "gradient": "jax.jit(jax.value_and_grad(objective)), float64 (no finite differences)"}


def kkt_box(grad, theta, lower, upper, free=None, *, stationarity_tol: float = KKT_TOLERANCES["stationarity"],
            active_tol: float = KKT_ACTIVE_TOL) -> dict:
    """KKT conditions of min f s.t. lower <= theta <= upper at ``theta`` (KinOpt's kkt_diagnostics without equality
    constraints), over the ``free`` coordinates.

    Bound multipliers from the active set: a lower bound is active when theta − l <= active_tol, an upper bound when
    u − theta <= active_tol; μ_l = max(g, 0) at an active lower bound, μ_u = max(−g, 0) at an active upper bound (the
    non-negative least-squares solution of g − μ_l + μ_u = 0 on the active set, which BVLS returns here).
    Residuals: stationarity max|g − μ_l + μ_u| / max(1, ‖g‖∞); primal feasibility max bound violation; dual feasibility
    max(−μ) (0 by construction); complementary slackness max|μ_l (θ − l)|, |μ_u (u − θ)|.

    Args:
        grad (array-like): Gradient at ``theta``.
        theta (array-like): The point (raw).
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        free (array-like | None): Boolean mask of the coordinates checked; None checks all.
        stationarity_tol (float): Tolerance of the stationarity condition (the other tolerances are
            ``KKT_TOLERANCES``).
        active_tol (float): Distance within which a bound is active.

    Returns:
        dict: conditions ({condition: {residual, tolerance, passed}}), passed, gradient_inf_norm, active_lower and
        active_upper (counts), active_tol and source.
    """
    g = np.asarray(grad, dtype=np.float64)
    x = np.asarray(theta, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    free = np.ones(x.size, bool) if free is None else np.asarray(free, bool)
    g, x, lo, hi = g[free], x[free], lo[free], hi[free]
    act_l = (x - lo) <= active_tol
    act_u = ((hi - x) <= active_tol) & ~act_l
    mu_l = np.where(act_l, np.maximum(g, 0.0), 0.0)
    mu_u = np.where(act_u, np.maximum(-g, 0.0), 0.0)
    gnorm = float(np.max(np.abs(g))) if g.size else 0.0
    stat = float(np.max(np.abs(g - mu_l + mu_u))) / max(1.0, gnorm) if g.size else 0.0
    primal = float(max(np.max(lo - x, initial=0.0), np.max(x - hi, initial=0.0), 0.0))
    dual = float(max(-np.min(mu_l, initial=0.0), -np.min(mu_u, initial=0.0), 0.0)) + 0.0
    comp = float(max(np.max(np.abs(mu_l * (x - lo)), initial=0.0), np.max(np.abs(mu_u * (hi - x)), initial=0.0)))
    tol = {**KKT_TOLERANCES, "stationarity": float(stationarity_tol)}
    conds = {"stationarity": stat, "primal feasibility": primal, "dual feasibility": dual,
             "complementary slackness": comp}
    rows = {c: {"residual": r, "tolerance": tol[c], "passed": bool(r <= tol[c])} for c, r in conds.items()}
    return {"conditions": rows, "passed": bool(all(v["passed"] for v in rows.values())), "gradient_inf_norm": gnorm,
            "active_lower": int(act_l.sum()), "active_upper": int(act_u.sum()), "active_tol": float(active_tol),
            "source": "active-set bound multipliers (no equality constraints)"}


def criteria_record(optimizer: str, *, maxiter: int = 0, options: dict | None = None) -> dict:
    """The stopping criteria of ``optimizer`` as recorded in metadata.json effective_settings ("optimizer_criteria").

    Args:
        optimizer (str): Optimizer name (case-insensitive).
        maxiter (int): The ProjectedGradient iteration limit (recorded for "projected_gradient").
        options (dict | None): Option values for "scipy-slsqp" (see ``slsqp_criteria``).

    Returns:
        dict: The criteria, with an "optimizer" key.

    Raises:
        ValueError: If ``optimizer`` is unknown.
    """
    name = str(optimizer).strip().lower()
    if name == "projected_gradient":
        return {"optimizer": "projected_gradient", "maxiter": int(maxiter), "tol": 1e-6,
                "tol_meaning": "jaxopt ProjectedGradient error (norm of the projected-gradient step) <= tol"}
    if name == "lbfgsb":
        return {"optimizer": "lbfgsb", **lbfgsb_criteria()}
    if name == "scipy-slsqp":
        return {"optimizer": "scipy-slsqp", **slsqp_criteria(options)}
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")


def _run_projected_gradient(objective, theta0, lower, upper, fixed_mask, fixed_values, maxiter, tol, logger_obj):
    """jaxopt ProjectedGradient via ``backend.optimize_scalar_objective``; returns the 10-tuple ``minimize_bounded``
    unpacks (theta, state, value, status, reason, iterations, nfev, ngev, wall time, criteria)."""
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
    """SciPy L-BFGS-B on the free coordinates with the exact JAX gradient; returns the same 10-tuple as
    ``_run_projected_gradient``. "converged" needs scipy's convergence, only finite evaluations and KKT <= pgtol."""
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


def _run_slsqp(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, logger_obj):
    """SciPy SLSQP on the free coordinates with the exact JAX gradient (one value-and-gradient per new point; SciPy
    asks for the value and the gradient at the same points).

    Returns the 10-tuple of ``_run_projected_gradient`` plus the acceptance record; "converged" means accepted.
    """
    from scipy.optimize import minimize

    from networkmodel.backend import ensure_jax_float64, project_bounds

    ensure_jax_float64()
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    base = np.asarray(project_bounds(theta0, lower, upper, fixed_mask, fixed_values), dtype=np.float64)
    free = (np.ones(base.size, bool) if fixed_mask is None else ~np.asarray(fixed_mask, bool)) & (lower < upper)
    vg = _value_and_grad(objective)
    counts = {"nfev": 0, "nonfinite": 0, "nonfinite_grad": 0}
    cache = {}

    def _eval(z):
        key = np.asarray(z, dtype=np.float64).tobytes()
        if cache.get("key") != key:
            x = base.copy()
            x[free] = z
            v, g = vg(x)
            v, g = float(v), np.asarray(g, dtype=np.float64)[free]
            counts["nfev"] += 1
            counts["nonfinite"] += int(not np.isfinite(v))
            counts["nonfinite_grad"] += int(not np.all(np.isfinite(g)))
            cache.update(key=key, v=v, g=g)
        return cache["v"], cache["g"]

    t0 = time.perf_counter()
    if free.any():
        res = minimize(lambda z: _eval(z)[0], base[free], jac=lambda z: _eval(z)[1], method="SLSQP",
                       bounds=list(zip(lower[free], upper[free])),
                       options={"maxiter": int(crit["maxiter"]), "ftol": float(crit["ftol"])})
        z = np.asarray(res.x, dtype=np.float64)
        success, msg, nit = bool(res.success), str(res.message), int(getattr(res, "nit", 0))
    else:  # nothing to optimize
        res, z, success, msg, nit = None, base[free], True, "no free coordinates", 0
    wall = time.perf_counter() - t0
    max_residual = float(max(np.max(lower[free] - z, initial=0.0), np.max(z - upper[free], initial=0.0), 0.0))
    theta = base.copy()
    theta[free] = np.clip(z, lower[free], upper[free])
    v_end, g_end = vg(theta)
    value, g_end = float(v_end), np.asarray(g_end, dtype=np.float64)
    kkt = kkt_box(g_end, theta, lower, upper, free, stationarity_tol=float(crit["kkt_stationarity_tol"]))
    clean = counts["nonfinite"] == 0 and counts["nonfinite_grad"] == 0 and np.isfinite(value)
    accepted = bool(success and clean and max_residual <= ACCEPT_RESIDUAL and kkt["passed"])
    reason = (f"SLSQP: {msg} (nit {nit}, nfev {counts['nfev']}); bound residual {max_residual:.3g}; KKT "
              f"stationarity {kkt['conditions']['stationarity']['residual']:.3g} "
              f"({'pass' if kkt['passed'] else 'fail'}); {'accepted' if accepted else 'not accepted'}")
    if counts["nonfinite"] or counts["nonfinite_grad"]:
        reason += f"; {counts['nonfinite']} non-finite value(s), {counts['nonfinite_grad']} non-finite gradient(s)"
    extra = {"success": success, "max_residual": max_residual, "kkt": kkt, "accepted": accepted,
             "kkt_stationarity": float(kkt["conditions"]["stationarity"]["residual"]), "kkt_passed": kkt["passed"]}
    criteria = {"optimizer": "scipy-slsqp", **crit}
    return theta, res, value, "converged" if accepted else "not_converged", reason, nit, counts["nfev"], \
        counts["nfev"], wall, criteria, extra


def minimize_bounded(objective, theta0, lower, upper, *, fixed_mask=None, fixed_values=None,
                     optimizer: str = "projected_gradient", maxiter: int = 20000, tol: float = 1e-6,
                     lbfgsb_options: dict | None = None, logger_obj=None, diagnostics: bool = True,
                     restart_on_stall: bool | None = None, slsqp_options: dict | None = None) -> OptimizerResult:
    """Minimize ``objective`` over the raw box ``[lower, upper]`` with the selected optimizer (see module docstring).

    N26(b) (owner DECISIONS_M2 2b): an L-BFGS-B run that ends ``near_converged`` (a line-search stall near the
    optimum) is restarted ONCE with a fresh L-BFGS-B (new memory) from its end point; the lower objective is kept,
    counts and wall time are summed, and the status/KKT before the restart are recorded. ``near_converged`` keeps its
    meaning (optimizer stall) when the restart stalls too.

    ``maxiter``/``tol`` are the ProjectedGradient iteration limit and tolerance; ``lbfgsb_options`` overrides the
    L-BFGS-B criteria (keys of LBFGSB_DEFAULTS). ``diagnostics=False`` skips the KKT/active-set evaluation (one extra
    value-and-gradient call) and reports NaN / empty sets.

    Args:
        objective (Callable): Scalar JAX objective of the raw parameter vector.
        theta0 (array-like): Raw start vector.
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        fixed_mask (array-like | None): Coordinates held at ``fixed_values``.
        fixed_values (array-like | None): Values of the fixed coordinates (required with ``fixed_mask``).
        optimizer (str): "projected_gradient", "lbfgsb" or "scipy-slsqp" (case-insensitive).
        maxiter (int): ProjectedGradient iteration limit.
        tol (float): ProjectedGradient tolerance.
        lbfgsb_options (dict | None): Overrides of the L-BFGS-B criteria.
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.
        diagnostics (bool): Compute the KKT diagnostics and the acceptance verdict.
        restart_on_stall (bool | None): L-BFGS-B restart from a near_converged stop; None uses the criteria's
            ``restart_on_stall``.
        slsqp_options (dict | None): Option values for the SLSQP criteria and the KKT stationarity tolerance.

    Returns:
        OptimizerResult: The result, with the acceptance record.

    Raises:
        ValueError: If ``optimizer`` is unknown, or ``fixed_mask`` is given without ``fixed_values``.
        RuntimeError: If the final objective is not finite.
    """
    import logging

    log = logger_obj or logging.getLogger(__name__)
    name = str(optimizer).strip().lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")
    if fixed_mask is not None and fixed_values is None:
        raise ValueError("fixed_values is required with fixed_mask.")
    extra = None
    if name == "projected_gradient":
        out = _run_projected_gradient(objective, theta0, lower, upper, fixed_mask, fixed_values, maxiter, tol, log)
    elif name == "scipy-slsqp":
        crit = slsqp_criteria(slsqp_options)
        log.info("[Optimizer] Selected optimizer backend: %s (%s)", OPTIMIZER_LABELS[name], crit)
        out = _run_slsqp(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, log)
        out, extra = out[:10], out[10]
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
    # scipy-slsqp: "converged" means accepted (KinOpt's rule); otherwise the KKT-residual classes apply as for the
    # other optimizers (near_converged / not_converged), so profiles and references treat every optimizer alike.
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
    if extra is None:  # the other optimizers: the same acceptance record, from the end point
        extra = acceptance_record(objective, theta, lower, upper, fixed_mask, own_success=_own_success(name, state,
                                                                                                        reason, it,
                                                                                                        maxiter),
                                  stationarity_tol=slsqp_criteria(slsqp_options)["kkt_stationarity_tol"],
                                  diagnostics=diagnostics, log=log)
    result = OptimizerResult(theta=theta, optimizer=name, label=OPTIMIZER_LABELS[name], status=status,
                             stop_reason=reason, iterations=it, n_fun_evals=nfev, n_grad_evals=ngev,
                             final_objective=value, criteria=criteria, wall_time_s=wall, state=state,
                             restarts=restarts, status_before_restart=status_before, kkt_before_restart=kkt_before,
                             **diag, **extra)
    log.info("[Optimizer] %s: status=%s; %s; objective=%.10g; KKT residual=%.3g; active set %d (lower %d, upper %d)",
             result.label, status, reason, value, result.kkt_residual, len(result.active_lower) +
             len(result.active_upper), len(result.active_lower), len(result.active_upper))
    return result


def _own_success(name, state, reason, iterations, maxiter) -> bool:
    """The optimizer's own convergence flag: L-BFGS-B scipy's ``success``; ProjectedGradient its tolerance reached."""
    if name == "lbfgsb":
        return bool(getattr(state, "success", False))
    return str(reason).startswith("tolerance reached")


def acceptance_record(objective, theta, lower, upper, fixed_mask=None, *, own_success: bool,
                      stationarity_tol: float = KKT_TOLERANCES["stationarity"], diagnostics: bool = True,
                      log=None) -> dict:
    """KinOpt/TFOpt acceptance record of an end point (success, max_residual, KKT verdict, accepted).

    The free coordinates exclude ``fixed_mask`` and degenerate boxes (lower == upper). A failure of the gradient or
    KKT evaluation is logged and leaves the verdict unset (kkt_passed and accepted False).

    Args:
        objective (Callable): Scalar JAX objective.
        theta (array-like): The end point (raw).
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        fixed_mask (array-like | None): Fixed coordinates.
        own_success (bool): The optimizer's own convergence flag.
        stationarity_tol (float): KKT stationarity tolerance.
        diagnostics (bool): When False, only success and max_residual are filled.
        log (logging.Logger | None): Logger for a failed KKT evaluation.

    Returns:
        dict: success, max_residual, kkt, kkt_stationarity, kkt_passed and accepted.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    free = (np.ones(theta.size, bool) if fixed_mask is None else ~np.asarray(fixed_mask, bool)) & (lower < upper)
    residual = float(max(np.max(lower[free] - theta[free], initial=0.0),
                         np.max(theta[free] - upper[free], initial=0.0), 0.0))
    out = {"success": bool(own_success), "max_residual": residual, "kkt": {}, "kkt_stationarity": float("nan"),
           "kkt_passed": False, "accepted": False}
    if not diagnostics:
        return out
    try:
        _, g = _value_and_grad(objective)(theta)
        kkt = kkt_box(np.asarray(g, dtype=np.float64), theta, lower, upper, free, stationarity_tol=stationarity_tol)
    except Exception as exc:  # reported, not hidden
        (log or __import__("logging").getLogger(__name__)).warning("[Optimizer] KKT verdict failed: %s", exc)
        return out
    out.update(kkt=kkt, kkt_stationarity=float(kkt["conditions"]["stationarity"]["residual"]),
               kkt_passed=bool(kkt["passed"]),
               accepted=bool(own_success and residual <= ACCEPT_RESIDUAL and kkt["passed"]))
    return out
