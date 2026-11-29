"""Empirical-Bayes pooling (POOLING_GENERAL): mu and tau of a pooled prior group from a Laplace-approximate marginal
likelihood, in an EM-style outer loop around the usual fit. It is the point-estimate approximation of the hierarchical
model; full posterior sampling is a later phase.

Per pool g the members' prior is ln θ_k ~ N(mu_g, tau_g²), held FIXED during each inner fit (a convex term, so tau
cannot collapse inside a fit).

Outer iteration:
a) inner fit with (mu_g, tau_g) fixed;
b) m_k = ln θ̂_k and V_k = Laplace posterior variance of ln θ_k (``ln_variances``);
c) mu_g = mean_k m_k (unweighted); tau_g from the MAP step ``tau_update``;
d) stop when |Δmu_g| < tol, |Δtau_g|/tau_g < tol for every pool and the objective changed by less than obj_rtol.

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
MAX_ITER = 20
TOL = 1e-3
OBJ_RTOL = 1e-7  # N26 comparison threshold
EXACT_HESSIAN_MAX = 500


class EmpiricalBayesError(RuntimeError):
    """The Laplace step cannot be computed, or the run is not a result. ``record`` (from fit_pools) holds what was
    computed up to the failure."""

    record: dict | None = None


def tau_update(S: float, K: int, tau0: float = TAU0, s_tau: float = S_TAU) -> float:
    """argmax over u = ln tau of −K u − S/(2 e^{2u}) − (u − ln tau0)²/(2 s_tau²), S = Σ_k ((m_k − mu)² + V_k).
    The derivative −K + S e^{−2u} − (u − ln tau0)/s_tau² is strictly decreasing: one root."""

    def d(u):
        return -K + S * math.exp(-2.0 * u) - (u - math.log(tau0)) / s_tau ** 2

    lo, hi = math.log(1e-8), math.log(1e8)
    if d(lo) <= 0.0:
        return math.exp(lo)
    return math.exp(brentq(d, lo, hi, xtol=1e-14))


def pool_update(m, V, tau0: float = TAU0, s_tau: float = S_TAU):
    """(mu, tau, number of members used for tau). Members without a variance (V = NaN: at a bound) count for mu but are
    left out of the tau update."""
    m, V = np.asarray(m, float), np.asarray(V, float)
    mu = float(np.mean(m))
    ok = np.isfinite(V)
    if not ok.any():
        raise EmpiricalBayesError("no pool member has a posterior variance (all at a bound)")
    S = float(np.sum((m[ok] - mu) ** 2 + V[ok]))
    return mu, tau_update(S, int(ok.sum()), tau0, s_tau), int(ok.sum())


def ln_variances(f, theta, *, ln_theta, members, free, kappa, method: str = "auto", derivatives: str = "reverse"):
    """Laplace posterior variance of ln θ for the coordinates ``members`` of the raw vector ``theta``.

    ``f``: the full penalised objective (data + all priors) of the raw vector; ``ln_theta``: raw -> ln physical
    (elementwise); ``free``: mask of coordinates that are neither fixed nor at an active bound. Returns one value per
    member, NaN where the member is not free. method "hessian" (exact jax.hessian), "cg" (Hessian-vector products and
    conjugate gradients, exact diagonal entries of H⁻¹ for the members) or "auto" (hessian up to 500 free
    coordinates). derivatives "reverse" (grad/jacrev) or "forward" (jacfwd throughout, for an ODE objective built with
    the forward-mode adjoint: the default adjoint cannot be differentiated twice)."""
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
    if want:
        if derivatives not in ("reverse", "forward"):
            raise ValueError(f"unknown derivatives {derivatives!r}")
        forward = derivatives == "forward"
        grad = jax.jacfwd(f) if forward else jax.grad(f)
        if method == "hessian":
            second = jax.jacfwd(grad) if forward else jax.jacrev(grad)
            H = np.asarray(jax.jit(second)(theta), float)[np.ix_(idx, idx)]
            H = 0.5 * (H + H.T)
            try:
                L = np.linalg.cholesky(H)
            except np.linalg.LinAlgError as exc:
                raise EmpiricalBayesError(
                    f"Hessian of the free coordinates is not positive definite (smallest eigenvalue "
                    f"{np.linalg.eigvalsh(H)[0]:.3g})") from exc
            Linv = np.linalg.solve(L, np.eye(idx.size))
            diag = np.sum(Linv * Linv, axis=0)
            for i, j in want:
                var_raw[i] = diag[j]
        elif method == "cg":
            ij = jnp.asarray(idx)
            if forward:
                full = jnp.zeros_like(theta)
                hvp = jax.jit(lambda v: jax.jvp(grad, (theta,), (full.at[ij].set(v),))[1][ij])
            else:
                hvp = jax.jit(lambda v: jax.grad(lambda x: jnp.vdot(grad(x)[ij], v))(theta)[ij])
            for i, j in want:
                var_raw[i] = _cg_diagonal(lambda v: np.asarray(hvp(jnp.asarray(v)), float), idx.size, j)
        else:
            raise ValueError(f"unknown method {method!r}")
    chain = np.asarray(jax.vmap(jax.grad(lambda x: jnp.sum(ln_theta(jnp.reshape(x, (1,))))))(theta), float)
    return chain[members] ** 2 * 2.0 * float(kappa) * var_raw


def _cg_diagonal(matvec, n: int, j: int, rtol: float = 1e-12) -> float:
    """[H⁻¹]_jj from H x = e_j by conjugate gradients."""
    b = np.zeros(n)
    b[j] = 1.0
    x, r = np.zeros(n), b.copy()
    p, rr = r.copy(), 1.0
    for _ in range(10 * n + 10):
        Hp = matvec(p)
        curv = float(p @ Hp)
        if curv <= 0.0:
            raise EmpiricalBayesError("Hessian of the free coordinates is not positive definite (negative curvature)")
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
                        obj_rtol: float = OBJ_RTOL, tau_min: float = TAU_MIN, logger=None, history=None) -> dict:
    """EM-style outer loop.

    ``initial``: {pool: (mu, tau)}. ``inner(values, theta_start)`` fits with those values fixed and returns
    {theta, objective, ln_members: {pool: array}, V: {pool: array, NaN where not free}}.
    Returns {status: "converged" | "empirical_bayes_floor" | "empirical_bayes_not_converged", iterations, values (the
    updated mu, tau), values_fit (those of the last inner fit), theta, objective, history}."""
    values = {g: (float(mu), float(tau)) for g, (mu, tau) in initial.items()}
    theta, previous = np.asarray(theta0, float), None
    history = [] if history is None else history  # the caller's list survives a failure
    status = "empirical_bayes_not_converged"
    for it in range(1, int(max_iter) + 1):
        res = inner(values, theta)
        theta = np.asarray(res["theta"], float)
        new, records = {}, {}
        for g in values:
            mu, tau, n_used = pool_update(res["ln_members"][g], res["V"][g])
            new[g] = (mu, tau)
            V = np.asarray(res["V"][g], float)
            Vf = V[np.isfinite(V)]
            records[g] = {"min": float(Vf.min()), "median": float(np.median(Vf)), "max": float(Vf.max()),
                          "n_used": n_used, "n_members": int(V.size)}
        entry = {"iteration": it, "mu": {g: new[g][0] for g in new}, "tau": {g: new[g][1] for g in new},
                 "mu_fit": {g: values[g][0] for g in values}, "tau_fit": {g: values[g][1] for g in values},
                 "objective": float(res["objective"]), "V": records}
        if "terms" in res:
            entry["terms"] = res["terms"]
        history.append(entry)
        if logger:
            logger.info("[EmpiricalBayes] iteration %d: objective %.10g; %s", it, res["objective"],
                        "; ".join(f"{g}: mu {new[g][0]:.4f}, tau {new[g][1]:.4f}, n {records[g]['n_used']}"
                                  for g in new))
        floored = any(tau <= tau_min for _, tau in new.values())
        settled = all(abs(new[g][0] - values[g][0]) < tol and abs(new[g][1] - values[g][1]) / values[g][1] < tol
                      for g in values)
        if previous is not None:
            settled = settled and abs(res["objective"] - previous) <= obj_rtol * max(abs(previous), 1e-300)
        fitted, values, previous = values, new, float(res["objective"])
        if floored:
            status = "empirical_bayes_floor"
            break
        if settled and previous is not None and it > 1:
            status = "converged"
            break
    return {"status": status, "iterations": len(history), "values": values, "values_fit": fitted, "theta": theta,
            "objective": history[-1]["objective"], "history": history}


AT_BOUND_RTOL = 1e-8


def fit_pools(prior, make_problem, fit, *, theta0, lower, upper, fixed, kappa, ln_theta, logger=None) -> dict:
    """The outer loop around the usual fit.

    ``make_problem(prior)`` builds the objective (``.objective(raw)``); ``fit(problem, theta_start, label)`` runs the
    usual fit with theta_start as its first start and returns (theta, objective). Run 0 ("none") uses the independent
    prior: it is the baseline of the reported shifts and the warm start of iteration 1.
    Returns {prior (pools at the final mu, tau), theta (last inner optimum), theta_none, record}. A floored tau is a
    failure (EmpiricalBayesError); no convergence within max_iter is labelled in the record."""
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
        V = ln_variances(problem.objective if second is None else second(), theta, ln_theta=ln_theta,
                         members=members, free=free, kappa=kappa, method=method,
                         derivatives="reverse" if second is None else "forward")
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
        return out

    record = {"variance_method": method, "tau_hyperprior": f"ln tau ~ N(ln {TAU0:g}, {S_TAU:g}^2), MAP in ln tau",
              "tau_min": TAU_MIN, "mu_update": "unweighted mean of ln theta over the pool", "kappa": float(kappa),
              "none_objective": float(f_none), "none_wall_s": wall_none}
    history = []

    def _flat(entries):
        for entry in entries:
            entry.update(entry.pop("terms", {}))
        return entries

    try:
        res = run_empirical_bayes(prior.initial_pool_values(), inner, theta0=theta_none, logger=logger,
                                  history=history)
    except Exception as exc:
        error = exc if isinstance(exc, EmpiricalBayesError) else EmpiricalBayesError(f"empirical_bayes failed: {exc}")
        error.record = {**record, "status": "empirical_bayes_failed", "error": str(exc), "iterations": len(history),
                        "history": _flat(history)}
        raise error from exc
    _flat(res["history"])
    ln_final = np.asarray(ln_theta(res["theta"]), float)
    ln_none = np.asarray(ln_theta(theta_none), float)
    shifts = {names[k]: float(ln_final[k] - ln_none[k]) for ks in pools.values() for k in ks}
    record.update(status=res["status"], iterations=res["iterations"], history=res["history"],
                  shift_note="shift in ln theta of the last outer-loop optimum vs the \"none\" fit",
                  pools={g: {"mu": res["values"][g][0], "tau": res["values"][g][1],
                             "members": [names[k] for k in ks],
                             "shift_vs_none": {names[k]: shifts[names[k]] for k in ks}}
                         for g, ks in pools.items()})
    final = prior.with_pool_values(res["values"], iteration=res["iterations"], shifts=shifts)
    out = {"prior": final, "theta": res["theta"], "theta_none": theta_none, "record": record}
    if res["status"] == "empirical_bayes_floor":
        error = EmpiricalBayesError(f"empirical_bayes_floor: tau reached tau_min = {TAU_MIN} "
                                    f"({ {g: v[1] for g, v in res['values'].items()} }); not a result")
        error.record = record
        raise error
    return out
