"""JAXopt/Diffrax single-objective parameter estimation for protwise models."""
from __future__ import annotations

import logging
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from config.constants import ODE_MODEL, USE_REGULARIZATION, get_num_params, get_param_names
from config.helpers import randmod_subset_masks
from networkmodel.backend import optimize_scalar_objective_tracked, solve_diffrax, DiffraxSolverConfig
from protwise.models.diffrax_solver import make_local_model_rhs, rna_time_grid

logger = logging.getLogger(__name__)

# Keep this deliberately small: the objective is already normalized by data scale, so
# this only discourages extreme rates without making small/flat dynamics attractive.
REGULARIZATION_WEIGHT = 1e-6
_MIN_PHYS_PARAM = 1e-8
_UNBOUNDED_UPPER_CAP = 1e6


def _canonical_model_name(model_name: str | None) -> str:
    model = str(model_name or ODE_MODEL).strip().lower()
    aliases = {"dist": "distmod", "distributive": "distmod", "succ": "succmod", "successive": "succmod",
               "random": "randmod"}
    return aliases.get(model, model)


def to_opt_space(params_phys, model_name: str | None = None):
    """Map physical kinetic parameters to optimizer coordinates.

    ProjectedGradient already enforces box constraints, so the optimizer space is
    intentionally identical to physical space.  This avoids the old mixed
    softplus/log/bounds parameterization where bounds were specified in physical
    units but optimization happened in a transformed space for only some models.
    """
    _canonical_model_name(model_name)  # validate/normalize for future extensions
    return np.asarray(params_phys, dtype=np.float64)


def from_opt_space(theta_opt, model_name: str | None = None):
    """Map optimizer coordinates to physical kinetic parameters."""
    _canonical_model_name(model_name)
    return jnp.asarray(theta_opt, dtype=jnp.float64)


def _as_bound_pair(value, name: str) -> tuple[float, float]:
    try:
        lo, hi = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Bound for {name!r} must be a (lower, upper) pair; got {value!r}.") from exc
    lo_f, hi_f = float(lo), float(hi)
    if not np.isfinite(lo_f):
        lo_f = 0.0
    if hi_f < lo_f:
        raise ValueError(f"Bound for {name!r} must satisfy upper >= lower; got {(lo_f, hi_f)!r}.")
    return lo_f, hi_f


def _bounds_for_name(name: str, bounds: dict) -> tuple[float, float]:
    if name in bounds:
        return _as_bound_pair(bounds[name], name)
    if name.startswith("S") and "S(i)" in bounds:
        return _as_bound_pair(bounds["S(i)"], name)
    if name.startswith("D") and name != "D" and "D(i)" in bounds:
        return _as_bound_pair(bounds["D(i)"], name)
    raise ValueError(f"No bounds supplied for parameter {name!r}.")


def _normalize_bounds(bounds, model_name: str, num_psites: int):
    """Return physical lower/upper arrays in get_param_names() order.

    This replaces np.resize-based padding/repetition.  Resizing silently mapped,
    for example, a site bound onto a base kinetic parameter when the requested
    parameter count differed from the six CLI bound entries.
    """
    n_params = get_num_params(model_name, num_psites)
    if bounds is None:
        return np.full(n_params, _MIN_PHYS_PARAM, dtype=np.float64), np.full(n_params, 10.0, dtype=np.float64)

    if isinstance(bounds, dict):
        names = get_param_names(num_psites, model_name)
        pairs = [_bounds_for_name(name, bounds) for name in names]
        lower = np.asarray([p[0] for p in pairs], dtype=np.float64)
        upper = np.asarray([p[1] for p in pairs], dtype=np.float64)
    else:
        if len(bounds) != 2:
            raise ValueError("bounds must be None, a dict, or a (lower, upper) pair.")
        lower = np.asarray(bounds[0], dtype=np.float64).reshape(-1)
        upper = np.asarray(bounds[1], dtype=np.float64).reshape(-1)
        if lower.size == 1:
            lower = np.full(n_params, float(lower[0]), dtype=np.float64)
        if upper.size == 1:
            upper = np.full(n_params, float(upper[0]), dtype=np.float64)
        if lower.size != n_params or upper.size != n_params:
            raise ValueError(
                f"Bounds length mismatch for {model_name}: lower={lower.size}, upper={upper.size}, expected {n_params}."
            )

    # Preserve explicit zero-fixed boxes such as (0, 0); only truly negative
    # lower bounds are lifted into the positive kinetic-parameter domain.
    lower = np.where(lower < 0.0, _MIN_PHYS_PARAM, lower)
    if np.any(np.isnan(upper) | (upper == -np.inf)):
        raise ValueError("Upper bounds must not be NaN or -inf.")
    if np.any(upper == np.inf):
        # Treat +inf as intentionally unbounded above, represented by a large
        # numeric cap for stable finite initialization/projection in JAXopt.
        upper = np.where(upper == np.inf, _UNBOUNDED_UPPER_CAP, upper)
    if np.any(upper < lower):
        raise ValueError("Parameter bounds must satisfy upper >= lower after normalization.")
    return lower, upper


def _loss_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 1.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    dyn = float(np.ptp(finite))
    var = float(np.var(finite))
    mag = float(np.mean(np.abs(finite)))
    return max(var, 0.25 * dyn * dyn, mag * mag, 1.0, 1e-8)


def aggregate_randmod_phospho(sol, num_psites):
    """Aggregate randmod subset states into site-level phospho predictions.

    Observations are site-level, while randmod states are subset-level. For example,
    site 1 signal is P1 + P12 + P13 + P123, so multi-site states must contribute
    to every site they contain.
    """
    m = (1 << int(num_psites)) - 1
    subset_states = sol[:, 2: 2 + m]
    subset_masks = randmod_subset_masks(num_psites)
    if num_psites == 3:
        assert subset_masks == (1, 2, 4, 3, 5, 6, 7)
    membership = jnp.asarray(
        [[1.0 if mask & (1 << site_idx) else 0.0 for mask in subset_masks] for site_idx in range(num_psites)],
        dtype=sol.dtype,
    )
    return membership @ subset_states.T


def _split_predictions(sol_grid, num_psites, t_idx, rna_idx, model_name: str | None = None):
    """Split a solution on the rna_time_grid union grid: RNA at rna_idx, protein/phospho at t_idx (P1)."""
    sol = sol_grid[t_idx]
    pr = sol[:, 1]
    model = _canonical_model_name(model_name)
    if num_psites and model == "randmod":
        ph = aggregate_randmod_phospho(sol, num_psites)
    else:
        ph = sol[:, 2:2 + num_psites].T if num_psites else jnp.zeros((0, sol.shape[0]), dtype=sol.dtype)
    r_fit = sol_grid[rna_idx, 0]
    return r_fit, pr, ph


def _has_nan(target) -> bool:
    """True if any target value is NaN (decided once, outside the traced computation)."""
    return any(np.isnan(np.asarray(v, dtype=np.float64)).any() for v in target.values())


def count_nan_targets(target) -> dict:
    """Number of NaN (masked) targets per layer (P8)."""
    return {k: int(np.isnan(np.asarray(v, dtype=np.float64)).sum()) for k, v in target.items()}


def _masked_mse(pred, obs):
    obs = jnp.asarray(obs, dtype=jnp.float64)
    finite = jnp.isfinite(obs)
    n = jnp.maximum(jnp.sum(finite), 1)
    return jnp.sum(jnp.where(finite, (pred - jnp.where(finite, obs, 0.0)) ** 2, 0.0)) / n


def protwise_objective(theta, target, init_cond, num_psites, time_points, mode_weights, model_name: str | None = None,
                       drive=None):
    # drive: optional kinase drive (KNOWN_ISSUES P10); None = the legacy constant-input RHS (bit-identical path).
    # The initial state (init_cond, ic_policy "steady_state") is the steady state of the constant model, i.e. of the
    # driven model with the drive held at its t0 value u = 1.
    model = _canonical_model_name(model_name)
    if callable(init_cond):  # Round 2 item 13: initial state from the IC policy, from the current parameters
        n_model = get_num_params(model, num_psites)
        params = from_opt_space(jnp.asarray(theta)[:n_model], model)
        y0 = init_cond(params, jnp.asarray(theta)[n_model:] if getattr(init_cond, "n_estimate", 0) else None)
    else:
        params = from_opt_space(theta, model)
        y0 = jnp.asarray(init_cond, dtype=jnp.float64)
    rhs = make_local_model_rhs(model, num_psites, drive)
    grid, t_idx, rna_idx = rna_time_grid(time_points, int(mode_weights["n_rna"]), mode_weights.get("rna_times"))
    sol = solve_diffrax(
        y0,
        jnp.asarray(grid, dtype=jnp.float64),
        params=params,
        rhs=rhs,
        config=DiffraxSolverConfig(),
    )
    r_fit, pr_fit, ph_fit = _split_predictions(sol, num_psites, t_idx, rna_idx, model)
    total = jnp.asarray(0.0, dtype=jnp.float64)
    if not _has_nan(target):
        # No missing targets: the original expressions (bit-identical to before P8).
        if mode_weights["fit_mrna"]:
            total += jnp.mean((r_fit.reshape(-1) - target["mrna"]) ** 2) / mode_weights["scale_mrna"]
        if mode_weights["fit_protein"]:
            total += jnp.mean((pr_fit.reshape(-1) - target["protein"]) ** 2) / mode_weights["scale_protein"]
        if mode_weights["fit_phospho"]:
            total += jnp.mean((ph_fit.reshape(-1) - target["phospho"]) ** 2) / mode_weights["scale_phospho"]
    else:
        # P8: NaN targets are masked (mean over the finite targets of each layer; counted by the caller).
        for key, pred, scale in (("mrna", r_fit, "scale_mrna"), ("protein", pr_fit, "scale_protein"),
                                 ("phospho", ph_fit, "scale_phospho")):
            if mode_weights[f"fit_{key}"]:
                total += _masked_mse(pred.reshape(-1), target[key]) / mode_weights[scale]
    if USE_REGULARIZATION:
        total += REGULARIZATION_WEIGHT * jnp.mean(params * params)
    return jnp.asarray(total, dtype=jnp.float64)


def normest(gene, pr_data, p_data, r_data, init_cond, num_psites, time_points, bounds, drive=None):
    """Estimate local-model parameters with a deterministic JAXopt projected-gradient path.

    ``drive``: optional protwise.models.kinase_drive.SiteDrive ([ode] kinase_drive = "kinopt"); None = legacy.
    """
    model = _canonical_model_name(ODE_MODEL)
    expected_state = 2 + ((1 << int(num_psites)) - 1 if model == "randmod" else int(num_psites))
    ic_dim = init_cond.state_dim if callable(init_cond) else len(init_cond)
    if ic_dim != expected_state:
        raise ValueError(
            f"[{gene}] Initial condition length {ic_dim} does not match {model} state dimension {expected_state}.")
    n_ic = int(getattr(init_cond, "n_estimate", 0)) if callable(init_cond) and init_cond.policy == "estimate" else 0

    pr = np.asarray(pr_data, dtype=np.float64).reshape(-1)
    ph = np.asarray(p_data, dtype=np.float64).reshape(-1)
    mrna = np.asarray(r_data, dtype=np.float64).reshape(-1)
    mode = {
        "fit_mrna": mrna.size > 0,
        "fit_protein": pr.size > 0,
        "fit_phospho": ph.size > 0,
        "n_rna": mrna.size,
        "scale_mrna": _loss_scale(mrna),
        "scale_protein": _loss_scale(pr),
        "scale_phospho": _loss_scale(ph),
    }
    active = [name for name, flag in
              (("mrna", mode["fit_mrna"]), ("protein", mode["fit_protein"]), ("phospho", mode["fit_phospho"])) if flag]
    if not active:
        raise ValueError(f"[{gene}] No protwise data layers available for fitting.")
    logger.info("[%s] Detected protwise data mode: %s", gene, "+".join(active))
    logger.info("[%s] Selected optimizer backend: jaxopt.ProjectedGradient", gene)
    logger.info("[%s] Selected solver backend: diffrax.Kvaerno4", gene)

    n_params = get_num_params(model, num_psites)
    lower_phys, upper_phys = _normalize_bounds(bounds, model, num_psites)
    theta0_phys = np.clip(0.5 * (lower_phys + upper_phys), lower_phys, upper_phys)
    theta0 = to_opt_space(theta0_phys, model)
    lower_opt = to_opt_space(lower_phys, model)
    upper_opt = to_opt_space(upper_phys, model)
    if n_ic:  # Round 2 item 13, ic_policy = "estimate": bounded free initial values for the unmeasured species
        from config.constants import IC_ESTIMATE_BOUNDS

        ic_lo = np.full(n_ic, float(IC_ESTIMATE_BOUNDS[0])); ic_hi = np.full(n_ic, float(IC_ESTIMATE_BOUNDS[1]))
        theta0 = np.concatenate([theta0, 0.5 * (ic_lo + ic_hi)])
        lower_opt = np.concatenate([lower_opt, ic_lo]); upper_opt = np.concatenate([upper_opt, ic_hi])

    target = {"mrna": jnp.asarray(mrna), "protein": jnp.asarray(pr), "phospho": jnp.asarray(ph)}
    masked = count_nan_targets(target)
    if any(masked.values()):
        logger.warning("[%s] Masked NaN targets (P8): %s", gene, masked)

    def objective(x):
        return protwise_objective(x, target, init_cond, num_psites, time_points, mode, model, drive)

    initial_value = float(objective(theta0))
    scaled_initial_value = float(objective(np.concatenate([np.clip(theta0_phys * 2.0, lower_phys, upper_phys),
                                                           np.asarray(theta0)[n_params:]])))
    logger.info("[%s] Initial scalar objective value: %.8g", gene, initial_value)
    logger.info("[%s] Objective at doubled/clipped initial physical parameters: %.8g", gene, scaled_initial_value)

    best, opt_info = optimize_scalar_objective_tracked(objective, theta0, lower_opt, upper_opt, maxiter=200,
                                                       tol=1e-7, logger_obj=logger)
    value = opt_info["best_objective"]
    if opt_info["status"] != "converged":
        logger.warning("[%s] Optimizer not converged: %s (returning the best iterate, iteration %d of %d)", gene,
                       "; ".join(opt_info["reasons"]), opt_info["best_iteration"], opt_info["iterations"])
    best = np.asarray(best, dtype=np.float64)
    if n_ic:
        init_cond.estimated = np.clip(best[n_params:], lower_opt[n_params:], upper_opt[n_params:])
        best = best[:n_params]
    final_params = np.asarray(from_opt_space(best, model), dtype=np.float64)
    final_params = np.clip(final_params, lower_phys, upper_phys)
    at_lower = np.mean(final_params <= (lower_phys + 1e-7 * np.maximum(1.0, np.abs(lower_phys))))
    logger.info("[%s] Final scalar objective value: %.8g (initial %.8g); fraction at lower bounds=%.3f", gene, value,
                initial_value, at_lower)
    logger.info("[%s] Optimizer iterations: %s", gene, opt_info["iterations"])

    rhs = make_local_model_rhs(model, num_psites, drive)
    grid, t_idx, rna_idx = rna_time_grid(time_points, mrna.size)
    y0_final = init_cond.value(final_params) if callable(init_cond) else np.asarray(init_cond, dtype=np.float64)
    sol_grid = np.asarray(solve_diffrax(y0_final, grid,
                                        params=final_params, rhs=rhs, config=DiffraxSolverConfig()), dtype=np.float64)
    sol = sol_grid[t_idx]
    r_fit = sol_grid[rna_idx, 0].reshape(-1) if mrna.size else np.asarray([], dtype=np.float64)
    pr_fit = sol[:, 1].reshape(-1)
    ph_fit = np.asarray(
        aggregate_randmod_phospho(jnp.asarray(sol), num_psites) if model == "randmod" and num_psites else sol[
            :, 2:2 + num_psites].T, dtype=np.float64).reshape(-1) if num_psites else np.asarray([], dtype=np.float64)
    seq_model_fit = np.concatenate(
        [r_fit if mode["fit_mrna"] else np.asarray([]), pr_fit if mode["fit_protein"] else np.asarray([]),
         ph_fit if mode["fit_phospho"] else np.asarray([])])
    target_fit = np.concatenate(
        [mrna if mode["fit_mrna"] else np.asarray([]), pr if mode["fit_protein"] else np.asarray([]),
         ph if mode["fit_phospho"] else np.asarray([])])
    errors = seq_model_fit - target_fit if target_fit.size == seq_model_fit.size else np.asarray([float(value)])
    estimated_params = np.vstack([final_params])
    model_fits = [(sol, seq_model_fit)]
    reg_term = float(REGULARIZATION_WEIGHT * np.mean(final_params * final_params)) if USE_REGULARIZATION else 0.0
    if final_params.size != n_params:
        raise ValueError(f"[{gene}] Estimated {final_params.size} parameters but {model} requires {n_params}.")
    return estimated_params, model_fits, errors, reg_term, opt_info
