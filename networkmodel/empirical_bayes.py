"""Empirical-Bayes pooling (POOLING_GENERAL): mu and tau of a pooled prior group from a Laplace-approximate marginal
likelihood, in an EM-style outer loop around the usual fit. It is the point-estimate approximation of the hierarchical
model; full posterior sampling is a later phase.

Per pool g the members' prior is ln θ_k ~ N(mu_g, tau_g²), held FIXED during each inner fit (a convex term, so tau
cannot collapse inside a fit).

Outer iteration:
a) inner fit with (mu_g, tau_g) fixed;
b) m_k = ln θ̂_k and V_k = Laplace posterior variance of ln θ_k (``ln_variances``);
c) mu_g = mean_k m_k (unweighted); tau_g from the MAP step ``tau_update``;
d) stop when mu_g and tau_g change by less than tol (relative; mu absolute while |mu| < 1) in two consecutive
   iterations; at most max_iter iterations, otherwise "empirical_bayes_not_converged" (flagged). The objective change
   is recorded as a diagnostic and does not stop the loop.

A member in a direction where the Hessian is not positive definite has no variance: it is left out of the tau update
and flagged; the run goes on. A pool with no variance at all keeps its tau and does not count as converged.

Objective units: f = 2·kappa·(−log posterior), kappa = the weight of one pseudo-observation (priors module), hence
Cov(θ_raw) = 2·kappa·H_f⁻¹. This is exact when lambda_m·sigma_m²/N_m is equal across modalities and an approximation
otherwise.

tau hyperprior: ln tau ~ N(ln tau0, s_tau²), tau0 = 1, s_tau = 1, MAP taken in ln tau (no 1/tau Jacobian), so a pool
without information stays at tau0.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import brentq

TAU0 = 1.0
S_TAU = 1.0
TAU_MIN = 0.05  # safety floor: reaching it is a failure of the run, not a result
MAX_ITER = 50
TOL = 1e-3
CONSECUTIVE = 2  # settled iterations in a row needed to call it converged
AT_INDEFINITE = 1e-8  # squared eigenvector component above which a coordinate lies in a non-positive direction
EXACT_HESSIAN_MAX = 500


class EmpiricalBayesError(RuntimeError):
    """The Laplace step cannot be computed, or the run is not a result.

    Attributes:
        record (dict | None): What was computed up to the failure (set by fit_pools).
    """

    record: dict | None = None


def tau_update(S: float, K: int, tau0: float = TAU0, s_tau: float = S_TAU) -> float:
    """Return the MAP tau of a pool from its sum of squares S and member count K.

    argmax over u = ln tau of −K u − S/(2 e^{2u}) − (u − ln tau0)²/(2 s_tau²), S = Σ_k ((m_k − mu)² + V_k).
    The derivative −K + S e^{−2u} − (u − ln tau0)/s_tau² is strictly decreasing: one root, found by brentq on
    u in (ln 1e-8, ln 1e8); if the derivative is already <= 0 at the lower end, 1e-8 is returned.

    Args:
        S (float): Σ_k ((m_k − mu)² + V_k).
        K (int): Number of members with a variance.
        tau0 (float): Centre of the tau hyperprior.
        s_tau (float): Sd of the ln tau hyperprior.

    Returns:
        float: tau.
    """

    def d(u):
        return -K + S * math.exp(-2.0 * u) - (u - math.log(tau0)) / s_tau ** 2

    lo, hi = math.log(1e-8), math.log(1e8)
    if d(lo) <= 0.0:
        return math.exp(lo)
    return math.exp(brentq(d, lo, hi, xtol=1e-14))


def hyper_change(old, new) -> float:
    """Return the largest relative change of (mu, tau); mu relative to max(|mu|, 1) (a relative change of a mean near 0
    on the ln scale is undefined).

    Args:
        old (tuple): Previous (mu, tau).
        new (tuple): New (mu, tau).

    Returns:
        float: The larger of the two changes.
    """
    return max(abs(new[0] - old[0]) / max(abs(old[0]), 1.0), abs(new[1] - old[1]) / old[1])


def pool_update(m, V, tau0: float = TAU0, s_tau: float = S_TAU, indefinite=None):
    """Return (mu, tau, number of members used for tau) of one pool.

    Members in an indefinite Hessian direction (mask ``indefinite``) are left out of the whole update (DECISIONS_S5 2d);
    with none left mu is None. Other members without a variance (V = NaN: at a bound) count for mu only; with no
    variance at all tau is None.

    Args:
        m (array-like): ln θ̂ of the members.
        V (array-like): Laplace posterior variance of ln θ per member (NaN: none).
        tau0 (float): Centre of the tau hyperprior.
        s_tau (float): Sd of the ln tau hyperprior.
        indefinite (array-like | None): Bool mask of members in an indefinite direction.

    Returns:
        tuple: (mu, tau, n_used); mu and tau may be None as described above.
    """
    m, V = np.asarray(m, float), np.asarray(V, float)
    if indefinite is not None:
        keep = ~np.asarray(indefinite, bool)
        m, V = m[keep], V[keep]
        if m.size == 0:
            return None, None, 0
    mu = float(np.mean(m))
    ok = np.isfinite(V)
    if not ok.any():
        return mu, None, 0
    S = float(np.sum((m[ok] - mu) ** 2 + V[ok]))
    return mu, tau_update(S, int(ok.sum()), tau0, s_tau), int(ok.sum())


def ln_variances(f, theta, *, ln_theta, members, free, kappa, method: str = "auto", derivatives: str = "reverse",
                 info: dict | None = None):
    """Return the Laplace posterior variance of ln θ for the coordinates ``members`` of the raw vector ``theta``.

    ``f``: the full penalised objective (data + all priors) of the raw vector; ``ln_theta``: raw -> ln physical
    (elementwise); ``free``: mask of coordinates that are neither fixed nor at an active bound. Returns one value per
    member, NaN where the member is not free. method "hessian" (exact jax.hessian), "cg" (Hessian-vector products and
    conjugate gradients, exact diagonal entries of H⁻¹ for the members) or "auto" (hessian up to 500 free
    coordinates). derivatives "reverse" (grad/jacrev) or "forward" (jacfwd throughout, for an ODE objective built with
    the forward-mode adjoint: the default adjoint cannot be differentiated twice). A member in a direction of
    non-positive curvature also gets NaN; its position is listed in ``info["indefinite"]``. The raw-coordinate variance
    is scaled by 2·kappa (objective units, see the module docstring) and by the squared derivative of ``ln_theta``.

    Args:
        f (Callable): Objective of the raw vector.
        theta (array-like): Raw vector at the optimum.
        ln_theta (Callable): Elementwise raw -> ln physical map.
        members (array-like): Coordinates whose variance is wanted.
        free (array-like): Bool mask of free coordinates.
        kappa (float): Weight of one pseudo-observation.
        method (str): "auto", "hessian" or "cg".
        derivatives (str): "reverse" or "forward".
        info (dict | None): If given, receives ``indefinite`` (positions in ``members``).

    Returns:
        np.ndarray: One variance per member.

    Raises:
        ValueError: Unknown ``method`` or ``derivatives``.
        EmpiricalBayesError: The Hessian of the free coordinates is not finite.
    """
    import jax
    import jax.numpy as jnp

    theta = jnp.asarray(theta, dtype=jnp.float64)
    members = np.asarray(members, dtype=int)
    free = np.asarray(free, dtype=bool)
    idx = np.flatnonzero(free)
    if method == "auto":
        method = "hessian" if idx.size <= EXACT_HESSIAN_MAX else "cg"
    pos = {int(k): j for j, k in enumerate(idx)}
    want = [(i, pos[int(k)]) for i, k in enumerate(members) if free[k]]
    var_raw = np.full(members.size, np.nan)
    indefinite = []
    if want:
        if derivatives not in ("reverse", "forward"):
            raise ValueError(f"unknown derivatives {derivatives!r}")
        forward = derivatives == "forward"
        grad = jax.jacfwd(f) if forward else jax.grad(f)
        if method == "hessian":
            second = jax.jacfwd(grad) if forward else jax.jacrev(grad)
            H = np.asarray(jax.jit(second)(theta), float)[np.ix_(idx, idx)]
            H = 0.5 * (H + H.T)
            if not np.all(np.isfinite(H)):
                raise EmpiricalBayesError("the Hessian of the free coordinates is not finite")
            try:
                L = np.linalg.cholesky(H)
                Linv = np.linalg.solve(L, np.eye(idx.size))
                diag = np.sum(Linv * Linv, axis=0)
                bad = np.zeros(idx.size, bool)
            except np.linalg.LinAlgError:  # variances over the positive directions; coordinates outside them only
                w, Q = np.linalg.eigh(H)
                pos_dir = w > idx.size * np.finfo(float).eps * max(float(w[-1]), 0.0)
                diag = np.sum(Q[:, pos_dir] ** 2 / w[pos_dir], axis=1)
                bad = np.sum(Q[:, ~pos_dir] ** 2, axis=1) > AT_INDEFINITE
            for i, j in want:
                if bad[j]:
                    indefinite.append(i)
                else:
                    var_raw[i] = diag[j]
        elif method == "cg":
            ij = jnp.asarray(idx)
            if forward:
                full = jnp.zeros_like(theta)
                hvp = jax.jit(lambda v: jax.jvp(grad, (theta,), (full.at[ij].set(v),))[1][ij])
            else:
                hvp = jax.jit(lambda v: jax.grad(lambda x: jnp.vdot(grad(x)[ij], v))(theta)[ij])
            for i, j in want:
                value = _cg_diagonal(lambda v: np.asarray(hvp(jnp.asarray(v)), float), idx.size, j)
                if value is None:
                    indefinite.append(i)
                else:
                    var_raw[i] = value
        else:
            raise ValueError(f"unknown method {method!r}")
    if info is not None:
        info["indefinite"] = [int(i) for i in indefinite]
    chain = np.asarray(jax.vmap(jax.grad(lambda x: jnp.sum(ln_theta(jnp.reshape(x, (1,))))))(theta), float)
    return chain[members] ** 2 * 2.0 * float(kappa) * var_raw


def _cg_diagonal(matvec, n: int, j: int, rtol: float = 1e-12) -> float | None:
    """Return ``[H⁻¹]_jj`` from H x = e_j by conjugate gradients; None if the iteration meets non-positive curvature.

    Raises:
        EmpiricalBayesError: Conjugate gradients did not converge within 10·n + 10 iterations.
    """
    b = np.zeros(n)
    b[j] = 1.0
    x, r = np.zeros(n), b.copy()
    p, rr = r.copy(), 1.0
    for _ in range(10 * n + 10):
        Hp = matvec(p)
        curv = float(p @ Hp)
        if curv <= 0.0:
            return None
        alpha = rr / curv
        x += alpha * p
        r -= alpha * Hp
        rr_new = float(r @ r)
        if math.sqrt(rr_new) <= rtol:
            return float(x[j])
        p = r + (rr_new / rr) * p
        rr = rr_new
    raise EmpiricalBayesError("conjugate gradients did not converge")


def run_empirical_bayes(initial, inner, *, theta0, max_iter: int = MAX_ITER, tol: float = TOL,
                        tau_min: float = TAU_MIN, logger=None, history=None, on_iteration=None) -> dict:
    """Run the EM-style outer loop.

    ``initial``: {pool: (mu, tau)}. ``inner(values, theta_start)`` fits with those values fixed and returns
    {theta, objective, ln_members: {pool: array}, V: {pool: array, NaN where there is no variance}} (optionally
    ``indefinite_mask``, ``terms``, ``members_indefinite``). ``on_iteration(history)`` is called after each iteration.
    The loop stops as "empirical_bayes_floor" as soon as a tau is <= ``tau_min``, as "converged" after ``CONSECUTIVE``
    settled iterations, otherwise after ``max_iter`` iterations.

    Args:
        initial (dict): pool -> (mu, tau) of the first inner fit.
        inner (Callable): The inner fit, as above.
        theta0 (array-like): Start of the first inner fit.
        max_iter (int): Maximum outer iterations.
        tol (float): Settled when the largest `hyper_change` is below this (and every pool has a variance).
        tau_min (float): Floor at which the run stops with "empirical_bayes_floor".
        logger (logging.Logger | None): Logs one line per iteration.
        history (list | None): List to append the iteration records to (kept by the caller if the loop fails).
        on_iteration (Callable | None): Called with the history after each iteration.

    Returns:
        dict: {status: "converged" | "empirical_bayes_floor" | "empirical_bayes_not_converged", iterations, values (the
            updated mu, tau), values_fit (those of the last inner fit), theta, objective, history}.
    """
    values = {g: (float(mu), float(tau)) for g, (mu, tau) in initial.items()}
    theta, previous, settled_in_a_row = np.asarray(theta0, float), None, 0
    history = [] if history is None else history  # the caller's list survives a failure
    status = "empirical_bayes_not_converged"
    for it in range(1, int(max_iter) + 1):
        res = inner(values, theta)
        theta = np.asarray(res["theta"], float)
        new, records, empty = {}, {}, []
        for g in values:
            mu, tau, n_used = pool_update(res["ln_members"][g], res["V"][g],
                                          indefinite=res.get("indefinite_mask", {}).get(g))
            if mu is None:  # every member is in an indefinite direction: mu is not updated either
                mu = values[g][0]
            if tau is None:  # no member has a variance: tau is not updated
                tau = values[g][1]
                empty.append(g)
            new[g] = (mu, tau)
            V = np.asarray(res["V"][g], float)
            Vf = V[np.isfinite(V)]
            records[g] = {**{name: (float(fn(Vf)) if Vf.size else None) for name, fn in
                             (("min", np.min), ("median", np.median), ("max", np.max))},
                          "n_used": n_used, "n_members": int(V.size)}
        objective = float(res["objective"])
        change = max(hyper_change(values[g], new[g]) for g in values)
        entry = {"iteration": it, "mu": {g: new[g][0] for g in new}, "tau": {g: new[g][1] for g in new},
                 "mu_fit": {g: values[g][0] for g in values}, "tau_fit": {g: values[g][1] for g in values},
                 "hyper_change": change, "objective": objective,
                 "objective_rel_change": None if previous is None else abs(objective - previous) / max(abs(previous),
                                                                                                      1e-300),
                 "V": records, "pools_without_variance": empty}
        for key in ("terms", "members_indefinite"):
            if key in res:
                entry[key] = res[key]
        history.append(entry)
        if logger:
            logger.info("[EmpiricalBayes] iteration %d: objective %.10g, change %.3g; %s", it, objective, change,
                        "; ".join(f"{g}: mu {new[g][0]:.4f}, tau {new[g][1]:.4f}, n {records[g]['n_used']}"
                                  for g in new))
        settled_in_a_row = settled_in_a_row + 1 if change < tol and not empty else 0
        floored = any(tau <= tau_min for _, tau in new.values())
        fitted, values, previous = values, new, objective
        if on_iteration is not None:
            on_iteration(history)
        if floored:
            status = "empirical_bayes_floor"
            break
        if settled_in_a_row >= CONSECUTIVE:
            status = "converged"
            break
    return {"status": status, "iterations": len(history), "values": values, "values_fit": fitted, "theta": theta,
            "objective": history[-1]["objective"], "history": history}


def _flags(status, history, max_iter) -> list:
    """Return what a reader of the outputs must see about this run: no convergence, members in an indefinite Hessian
    direction, and pools without any posterior variance.
    """
    flags = []
    if status != "converged":
        flags.append(f"NOT CONVERGED: {status} after {len(history)} of at most {max_iter} iterations")
    indefinite = sorted({name for h in history for name in h.get("members_indefinite", [])})
    if indefinite:
        last = history[-1].get("members_indefinite", [])
        flags.append(f"indefinite Hessian direction, left out of the mu and tau update: {', '.join(indefinite)} "
                     f"(in the last iteration: {', '.join(last) or 'none'})")
    empty = sorted({g for h in history for g in h.get("pools_without_variance", [])})
    if empty:
        flags.append(f"pools without any posterior variance in some iteration (tau kept): {', '.join(empty)}")
    return flags


AT_BOUND_RTOL = 1e-8


def fit_pools(prior, make_problem, fit, *, theta0, lower, upper, fixed, kappa, ln_theta, logger=None,
              max_iter: int = MAX_ITER, on_iteration=None) -> dict:
    """Run the outer loop around the usual fit.

    ``make_problem(prior)`` builds the objective (``.objective(raw)``); ``fit(problem, theta_start, label)`` runs the
    usual fit with theta_start as its first start and returns (theta, objective). Run 0 ("none") uses the independent
    prior: it is the baseline of the reported shifts and the warm start of iteration 1.
    Returns {prior (pools at the final mu, tau), theta (last inner optimum), theta_none, record}. A floored tau is a
    failure (EmpiricalBayesError); no convergence within max_iter and indefinite members are flagged in the record
    ("flags", "converged") and in the final priors. ``on_iteration(record)`` gets the record so far, status
    "running". Coordinates within ``AT_BOUND_RTOL`` of a bound get no variance.

    Args:
        prior (Prior): The run's Prior with "empirical_bayes" pools.
        make_problem (Callable): Prior -> objective.
        fit (Callable): ``fit(problem, theta_start, label) -> (theta, objective)``.
        theta0 (array-like): Start of the "none" fit (raw).
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        fixed (array-like | None): Bool mask of fixed coordinates.
        kappa (float): Weight of one pseudo-observation; must equal the prior strength.
        ln_theta (Callable): Elementwise raw -> ln physical map.
        logger (logging.Logger | None): Progress logger.
        max_iter (int): Maximum outer iterations.
        on_iteration (Callable | None): Progress callback.

    Returns:
        dict: ``prior``, ``theta``, ``theta_none`` and ``record``.

    Raises:
        EmpiricalBayesError: The prior strength is not one pseudo-observation, the loop failed (``record`` attached),
            or a tau reached the floor.
    """
    # The M-step assumes the members' prior is exactly N(mu, tau²) in likelihood units: one pseudo-observation.
    if not math.isclose(prior.strength, float(kappa), rel_tol=1e-12):
        raise EmpiricalBayesError(f"empirical_bayes needs pseudo_observations = 1 in the priors file (prior strength "
                                  f"{prior.strength:.6g}, one pseudo-observation weighs {float(kappa):.6g})")
    theta0, lower, upper = (np.asarray(a, float) for a in (theta0, lower, upper))
    fixed = np.zeros(theta0.size, bool) if fixed is None else np.asarray(fixed, bool)
    pools = prior.pools("empirical_bayes")
    names = [r["parameter"] for r in prior.rows]
    n_free_max = int((~fixed).sum())
    method = "hessian" if n_free_max <= EXACT_HESSIAN_MAX else "cg"

    t0 = time.perf_counter()
    theta_none, f_none = fit(make_problem(prior.independent()), theta0, "none")
    theta_none = np.asarray(theta_none, float)
    wall_none = time.perf_counter() - t0
    counter = {"it": 0}

    def inner(values, theta_start):
        counter["it"] += 1
        begin = time.perf_counter()
        problem = make_problem(prior.with_pool_values(values, iteration=counter["it"]))
        theta, objective = fit(problem, theta_start, f"iter_{counter['it']:02d}")
        theta = np.asarray(theta, float)
        at_bound = ((theta - lower <= AT_BOUND_RTOL * (1.0 + np.abs(lower)))
                    | (upper - theta <= AT_BOUND_RTOL * (1.0 + np.abs(upper))))
        free = ~fixed & ~at_bound
        members = np.concatenate([np.asarray(ks, int) for ks in pools.values()])
        lap = time.perf_counter()
        second = getattr(problem, "second_order_objective", None)  # an ODE objective: forward-mode Hessian
        info = {}
        V = ln_variances(problem.objective if second is None else second(), theta, ln_theta=ln_theta,
                         members=members, free=free, kappa=kappa, method=method,
                         derivatives="reverse" if second is None else "forward", info=info)
        ln = np.asarray(ln_theta(theta), float)
        out, start = {"theta": theta, "objective": float(objective), "ln_members": {}, "V": {}}, 0
        for g, ks in pools.items():
            out["ln_members"][g] = ln[np.asarray(ks)]
            out["V"][g] = V[start:start + len(ks)]
            start += len(ks)
        terms = {"n_free": int(free.sum()), "members_at_bound": [names[k] for k in members if at_bound[k]],
                 "laplace_s": time.perf_counter() - lap, "wall_s": time.perf_counter() - begin}
        raw = getattr(problem, "objective_raw", getattr(problem, "_objective_raw", None))
        if raw is not None:  # the networkmodel objective: (value, {term: value})
            terms["objective_terms"] = {k: float(v) for k, v in raw(theta)[1].items()}
        out["terms"] = terms
        out["members_indefinite"] = [names[members[i]] for i in info["indefinite"]]
        mask = np.isin(np.arange(members.size), info["indefinite"])
        out["indefinite_mask"], start = {}, 0
        for g, ks in pools.items():
            out["indefinite_mask"][g] = mask[start:start + len(ks)]
            start += len(ks)
        return out

    record = {"variance_method": method, "tau_hyperprior": f"ln tau ~ N(ln {TAU0:g}, {S_TAU:g}^2), MAP in ln tau",
              "tau_min": TAU_MIN, "mu_update": "unweighted mean of ln theta over the pool", "kappa": float(kappa),
              "none_objective": float(f_none), "none_wall_s": wall_none}
    history = []

    def _flat(entries):
        for entry in entries:
            entry.update(entry.pop("terms", {}))
        return entries

    def _progress(entries):
        if on_iteration is not None:
            on_iteration({**record, "status": "running", "converged": False, "iterations": len(entries),
                          "history": [{k: v for k, v in e.items()} for e in entries]})

    try:
        res = run_empirical_bayes(prior.initial_pool_values(), inner, theta0=theta_none, logger=logger,
                                  history=history, max_iter=max_iter, on_iteration=_progress)
    except Exception as exc:
        error = exc if isinstance(exc, EmpiricalBayesError) else EmpiricalBayesError(f"empirical_bayes failed: {exc}")
        error.record = {**record, "status": "empirical_bayes_failed", "error": str(exc), "iterations": len(history),
                        "history": _flat(history)}
        raise error from exc
    _flat(res["history"])
    ln_final = np.asarray(ln_theta(res["theta"]), float)
    ln_none = np.asarray(ln_theta(theta_none), float)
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
    out = {"prior": final, "theta": res["theta"], "theta_none": theta_none, "record": record}
    if res["status"] == "empirical_bayes_floor":
        error = EmpiricalBayesError(f"empirical_bayes_floor: tau reached tau_min = {TAU_MIN} "
                                    f"({ {g: v[1] for g, v in res['values'].items()} }); not a result")
        error.record = record
        raise error
    return out
