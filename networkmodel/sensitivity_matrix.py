"""Observable sensitivity matrix and Fisher information of a networkmodel run (T1.6; DYNESTYX memo §d).

S(φ) = ∂ỹ/∂φ, φ = ln θ of the free parameters, ỹ_r = h_r(θ)/σ_r the model observables of the loss rows (the fit's own
observables, backend.predict_observables), standardised by the per-row noise scale: the LK-1 σ̂_m on the ln scale
(observation_model log_fc_gaussian: h = ln FC) or, under the legacy data term, σ_m from the PROFILE_RULE approximation
σ̂² = f_ref / n_eff with the λ_m-implied modality variances (h = FC). Computed with jax.jacrev through the ODE solve.

F = SᵀS (Fisher information in log coordinates), optionally F_post = F + P with P = diag(1 / w_j²) the prior precision
of lognormal prior rows (priors_resolved.csv). From F: singular values of S, numerical rank (σ_k/σ_1 > rank_tol), the
near-null directions named by their loadings, predicted sd of ln θ_j (sqrt(diag F_post⁻¹)) and a predicted label
"two-sided" when θ̂_j·exp(±1.96 sd_j) lies inside both bounds.

Designs (extra rows evaluated with the same RHS and observables): see networkmodel.experiment_design.
"""
from __future__ import annotations

import numpy as np


def observable_function(problem, *, modalities=None):
    """(f(φ_free) -> standardised observables, free indices, row table) for a GlobalODEScalarObjective ``problem``
    (its sys, loss_data, data_mode, objective trajectory). φ = ln θ (physical) of the free parameters; the fixed ones
    and the box come from the problem's bounds."""
    import jax.numpy as jnp

    from networkmodel import parameterisation as P
    from networkmodel.backend import OBS_KEYS, likelihood_rows, predict_observables
    from networkmodel.baselines import FC_FLOOR

    traj = problem.trajectory_fn()
    lam = {"protein": problem.lambdas.get("protein", 1.0), "rna": problem.lambdas.get("rna", 1.0),
           "phospho": problem.lambdas.get("phospho", 1.0)}
    rows = likelihood_rows(problem.loss_data, problem.data_mode, lam)
    if modalities is not None:
        rows = {m: r for m, r in rows.items() if m in modalities}
    log_model = str(getattr(problem.sys, "observation_model", "linear_fc_mse")) == "log_fc_gaussian"
    free = np.asarray(problem.xu > problem.xl, dtype=bool)

    def to_raw(theta_phys):
        return jnp.log(theta_phys) if P.is_log() else theta_phys + jnp.log(-jnp.expm1(-theta_phys))

    def f(phi_free, base_raw, sigma):
        raw = jnp.asarray(base_raw).at[np.flatnonzero(free)].set(to_raw(jnp.exp(phi_free)))
        _, Y = traj(raw)
        preds = predict_observables(Y, problem.loss_data, problem.data_mode, networkmodel_layout=True)
        parts = []
        for m, r in rows.items():
            h = preds[m][0][jnp.asarray(r["index"])]
            h = jnp.log(jnp.maximum(h, FC_FLOOR)) if log_model else h
            parts.append(h * jnp.sqrt(jnp.asarray(r["w"])) / sigma[m])
        return jnp.concatenate(parts)

    table = []
    for m, r in rows.items():
        key = OBS_KEYS[m]
        for k in r["index"]:
            table.append({"modality": m, "row": int(k), "protein_index": int(problem.loss_data[f"p_{key}"][k]),
                          "time_index": int(problem.loss_data[f"t_{key}"][k])})
    return f, free, rows, table, log_model


def sensitivity_matrix(problem, theta_raw, sigma: dict, *, modalities=None) -> dict:
    """S at raw θ: {"S" [rows × free params], "y" (standardised observables), "free", "names" (if the problem has
    parameter names), "table"}."""
    import jax
    import jax.numpy as jnp

    from networkmodel import parameterisation as P

    f, free, rows, table, log_model = observable_function(problem, modalities=modalities)
    theta_raw = np.asarray(theta_raw, dtype=float)
    phi = np.log(np.asarray(P.to_physical_np(theta_raw), dtype=float))[free]
    sig = {m: jnp.asarray(float(sigma[m])) for m in rows}
    y = np.asarray(f(jnp.asarray(phi), jnp.asarray(theta_raw), sig))
    S = np.asarray(jax.jacrev(f)(jnp.asarray(phi), jnp.asarray(theta_raw), sig))
    return {"S": S, "y": y, "free": free, "table": table, "log_model": log_model, "phi": phi}


def fisher_summary(S, *, prior_precision=None, names=None, rank_tol=1e-6, flat_tol=None, theta=None, lower=None,
                   upper=None) -> dict:
    """Spectral summary of S and F = SᵀS (+ prior precision): singular values, numerical rank, near-null directions
    (right singular vectors with σ_k/σ_1 <= rank_tol, or the smallest ``flat_tol``-relative ones) with their largest
    loadings, predicted sd of ln θ_j, and the predicted two-sided labels."""
    S = np.asarray(S, dtype=float)
    p = S.shape[1]
    names = list(names) if names is not None else [f"p{j}" for j in range(p)]
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    rel = sv / sv[0] if sv.size and sv[0] > 0 else np.zeros_like(sv)
    rank = int(np.sum(rel > rank_tol))
    F = S.T @ S
    Fp = F + (np.diag(prior_precision) if prior_precision is not None else 0.0)
    try:
        cov = np.linalg.inv(Fp)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    except np.linalg.LinAlgError:
        sd = np.full(p, np.inf)
    null = []
    for k in range(len(sv)):
        if rel[k] <= (flat_tol if flat_tol is not None else rank_tol):
            v = Vt[k]
            top = np.argsort(-np.abs(v))[:4]
            null.append({"singular_value_rel": float(rel[k]),
                         "loadings": {names[j]: float(v[j]) for j in top if abs(v[j]) > 0.1}})
    labels = []
    for j in range(p):
        if theta is None or lower is None or upper is None or not np.isfinite(sd[j]):
            labels.append("not assessed")
            continue
        lo_j, hi_j = theta[j] * np.exp(-1.96 * sd[j]), theta[j] * np.exp(1.96 * sd[j])
        labels.append("two-sided (predicted)" if lo_j > lower[j] and hi_j < upper[j] else
                      "upper limit only (predicted)" if lo_j <= lower[j] < hi_j < upper[j] else
                      "lower limit only (predicted)" if lower[j] < lo_j and hi_j >= upper[j] else
                      "not identifiable (predicted)")
    sign, logdet = np.linalg.slogdet(Fp) if p else (1.0, 0.0)
    return {"singular_values": sv.tolist(), "relative": rel.tolist(), "rank": rank, "n_params": p,
            "near_null": null, "sd_ln": sd.tolist(), "labels": labels,
            "log_det_F": float(logdet) if sign > 0 else float("-inf"),
            "min_eigenvalue": float(np.linalg.eigvalsh(Fp).min()) if p else float("nan"),
            "condition_number": float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf")}
