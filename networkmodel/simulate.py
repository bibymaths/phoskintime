"""Simulate a System with Diffrax and extract protein, RNA, and phospho measurement tables.

``simulate_diffrax`` solves the network model at the system's current parameters with the JAX right-hand side the fit
uses (``networkmodel.backend``); ``measure_trajectory`` turns a solved trajectory into predicted fold-change tables;
``simulate_and_measure`` does both at the export solver settings (``EXPORT_SOLVER_SETTINGS``, the fit's, N5). The PINN
variants (``simulate_pinn_diffrax``, ``simulate_pinn_and_measure``) belong to the experimental PINN path. Importing the
module runs no simulation; it depends on ``networkmodel.config`` and ``networkmodel.backend``.
"""

import warnings
import numpy as np
import pandas as pd

import jax.numpy as jnp
import diffrax


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from networkmodel.config import MODEL, ODE_ABS_TOL, ODE_REL_TOL, ODE_MAX_STEPS
from networkmodel.backend import DiffraxSolverConfig, make_networkmodel_rhs, solve_diffrax



# Solver settings of the observation-time export (simulate_and_measure) = the fit's (N5); recorded in metadata.
EXPORT_SOLVER_SETTINGS = {"solver_name": "Kvaerno4", "rtol": float(ODE_REL_TOL), "atol": float(ODE_ABS_TOL),
                          "max_steps": int(ODE_MAX_STEPS)}

def combinatorial_site_signals_streaming(states, n_sites):
    """Return per-site combinatorial signals without building an ns x n_sites bit matrix.

    The signal of site ``j`` at each time is the sum of the states whose index has bit ``j`` set.

    Args:
        states (array-like): Time-by-state array of one protein's phosphorylation states.
        n_sites (int): Number of sites.

    Returns:
        np.ndarray: Time-by-site array (float64).

    Raises:
        ValueError: If ``states`` is not two-dimensional.
    """
    state_view = np.asarray(states, dtype=np.float64)
    if state_view.ndim != 2:
        raise ValueError("states must be a two-dimensional time-by-state array")
    ns = state_view.shape[1]
    n_sites = int(n_sites)
    out = np.empty((state_view.shape[0], n_sites), dtype=np.float64)
    masks = np.arange(ns, dtype=np.uint64)
    for site in range(n_sites):
        weights = ((masks >> np.uint64(site)) & np.uint64(1)).astype(np.float64, copy=False)
        out[:, site] = state_view @ weights
        del weights
    return out



def _warn_past_last_knot(sys, t_eval):
    """Simulations past the last kinase knot use the extrapolation policy: say so (N17, item 4)."""
    import logging

    from networkmodel.config import DRIVE_BASELINE_TAU, DRIVE_EXTRAPOLATION

    last = float(np.asarray(sys.kin.grid, dtype=float)[-1])
    t_end = float(np.asarray(t_eval, dtype=float)[-1])
    if t_end > last:
        policy = DRIVE_EXTRAPOLATION + (f" (tau = {DRIVE_BASELINE_TAU:g} min)" if DRIVE_EXTRAPOLATION == "baseline" else "")
        logging.getLogger("networkmodel.simulate").warning(
            "[Drive] Simulating to t = %g min, past the last kinase knot (%g min): drive_extrapolation = %s.",
            t_end, last, policy)

def simulate_diffrax(sys, t_eval, rtol=None, atol=None, max_steps=None, solver_name="Kvaerno4"):
    """Simulate a System over requested time points with Diffrax.

    Starts from ``sys.y0()`` with the system's current parameters (c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale) and
    the JAX RHS of ``backend.make_networkmodel_rhs`` (cached on the system as ``_cached_jax_rhs``). Logs a warning
    when ``t_eval`` ends past the last kinase knot.

    Args:
        sys: The network system.
        t_eval (array-like): Output times, from the first to the last.
        rtol (float | None): Relative tolerance; None uses ``config.ODE_REL_TOL``.
        atol (float | None): Absolute tolerance; None uses ``config.ODE_ABS_TOL``.
        max_steps (int | None): Step limit; None uses ``config.ODE_MAX_STEPS``.
        solver_name (str): Diffrax solver name.

    Returns:
        np.ndarray: The trajectory, one row per time in ``t_eval`` (float64).
    """
    y0 = np.asarray(sys.y0(), dtype=np.float64)
    cfg = DiffraxSolverConfig(
        solver_name=solver_name,
        rtol=float(ODE_REL_TOL if rtol is None else rtol),
        atol=float(ODE_ABS_TOL if atol is None else atol),
        max_steps=int(ODE_MAX_STEPS if max_steps is None else max_steps),
        root_max_steps=20,
    )
    _warn_past_last_knot(sys, t_eval)
    params = (sys.c_k, sys.A_i, sys.B_i, sys.C_i, sys.D_i, sys.Dp_i, sys.E_i,
              np.asarray([sys.tf_scale], dtype=np.float64))
    rhs = getattr(sys, "_cached_jax_rhs", None)
    if rhs is None:
        rhs = make_networkmodel_rhs(sys)
        sys._cached_jax_rhs = rhs

    return np.asarray(
        solve_diffrax(
            y0,
            np.asarray(t_eval, dtype=np.float64),
            params=params,
            rhs=rhs,
            config=cfg,
        ),
        dtype=np.float64,
    )

def jax_rhs_value(sys, t, y):
    """dy/dt of the fitted system at (t, y) from the JAX RHS used by the fit (N10; replaces System.rhs).

    Args:
        sys: The network system (its current parameters are used).
        t (float): Time.
        y (array-like): State vector.

    Returns:
        np.ndarray: dy/dt (float64).
    """
    params = (sys.c_k, sys.A_i, sys.B_i, sys.C_i, sys.D_i, sys.Dp_i, sys.E_i,
              np.asarray([sys.tf_scale], dtype=np.float64))
    rhs = getattr(sys, "_cached_jax_rhs", None)
    if rhs is None:
        rhs = make_networkmodel_rhs(sys)
        sys._cached_jax_rhs = rhs
    args = tuple(jnp.asarray(p, dtype=jnp.float64) for p in params)
    return np.asarray(rhs(jnp.asarray(float(t), dtype=jnp.float64), jnp.asarray(y, dtype=jnp.float64), args),
                      dtype=np.float64)


def measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho, scales=None, baseline_times=None):
    """Extract protein, RNA, and phospho measurement tables from a solved trajectory.

    ``scales`` (T1.3, networkmodel.observable_scaling.scales_from_trajectory): {series key: (s, b)}; a series listed
    there is predicted as s·h + b, every other series as its fold change.

    Fold changes are taken against the trajectory at the baseline time of each modality
    (``baselines.baseline_index``). Per protein, RNA is the state at ``idx.offset_y``; protein is the sum of the
    protein states. The phospho signal of a site depends on ``config.MODEL``: 2 (combinatorial) sums the states with
    the site's bit set; 1 (sequential) sums the states from that site's position on (N20); otherwise the site's own
    state. Series keys of ``scales`` are ("rna", protein), ("protein", protein) and ("phospho", protein, psite).

    Args:
        Y (array-like): Solved trajectory, one row per entry of ``times``.
        idx: The state index (proteins, offset_y, n_states, n_sites, sites).
        times (array-like): Times of the rows of ``Y``.
        t_points_p (array-like): Protein observation times kept in the output.
        t_points_r (array-like): RNA observation times kept in the output.
        t_points_pho (array-like): Phospho observation times kept in the output.
        scales (dict | None): {series key: (s, b)} or None.
        baseline_times (dict | None): The run's baseline times (``sys.baseline_times``); None uses the configured
            ones.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Protein (columns protein, time, pred_fc), RNA (protein,
        time, pred_fc) and phospho (protein, psite, time, pred_fc) tables, restricted to the given observation times.
    """
    Y = np.asarray(Y, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    def _bidx(t0: float) -> int:
        """Index of the time in ``times`` nearest ``t0``."""
        return int(np.argmin(np.abs(times - float(t0))))

    from networkmodel.baselines import baseline_index, model_fold_change  # baseline times defined once (N7)

    def _pred(key, h, base):
        """Prediction of series ``key``: s·h + b when ``scales`` lists it, else the fold change of h against base."""
        if scales and key in scales:
            s_j, b_j = scales[key]
            return s_j * h + b_j
        return model_fold_change(h, base)

    # The run's baseline times (sys.baseline_times; observable_reference), default the configured ones.
    prot_b = baseline_index(times, "protein", baseline_times)
    rna_b = baseline_index(times, "rna", baseline_times)
    pho_b = baseline_index(times, "phospho", baseline_times)

    rows_p, rows_r, rows_pho = [], [], []

    for i, gene in enumerate(idx.proteins):
        st = int(idx.offset_y[i])

        R = Y[:, st]
        fc_r = _pred(("rna", gene), R, R[rna_b])
        rows_r.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_r}))

        if MODEL == 2:
            ns = int(idx.n_states[i])
            n_sites = int(idx.n_sites[i])
            p0 = st + 1

            states = Y[:, p0:p0 + ns]
            tot = states.sum(axis=1)
            fc_p = _pred(("protein", gene), tot, tot[prot_b])
            rows_p.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_p}))

            if n_sites > 0:
                masks = np.arange(ns, dtype=np.uint64)
                for s_idx, psite in enumerate(idx.sites[i]):
                    weights = ((masks >> np.uint64(s_idx)) & np.uint64(1)).astype(np.float64, copy=False)
                    sig = states @ weights
                    fc = _pred(("phospho", gene, psite), sig, sig[pho_b])
                    rows_pho.append(
                        pd.DataFrame(
                            {
                                "protein": gene,
                                "psite": psite,
                                "time": times,
                                "pred_fc": fc,
                            }
                        )
                    )
                    del weights, sig
                del masks
            del states

        else:
            ns = int(idx.n_sites[i])

            P0 = Y[:, st + 1]
            if ns > 0:
                P_sites = Y[:, st + 2: st + 2 + ns]
                pho_total = P_sites.sum(axis=1)
            else:
                P_sites = None
                pho_total = np.zeros_like(P0)

            tot = P0 + pho_total
            fc_p = _pred(("protein", gene), tot, tot[prot_b])
            rows_p.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_p}))

            if P_sites is not None:
                for s_idx, psite in enumerate(idx.sites[i]):
                    # N20: sequential state k holds k+1 sites (in site order) -> site occupancy = sum of states s..n-1
                    sig = P_sites[:, s_idx:].sum(axis=1) if MODEL == 1 else P_sites[:, s_idx]
                    fc = _pred(("phospho", gene, psite), sig, sig[pho_b])
                    rows_pho.append(
                        pd.DataFrame(
                            {
                                "protein": gene,
                                "psite": psite,
                                "time": times,
                                "pred_fc": fc,
                            }
                        )
                    )

    df_p = pd.concat(rows_p, ignore_index=True) if rows_p else pd.DataFrame(columns=["protein", "time", "pred_fc"])
    df_r = pd.concat(rows_r, ignore_index=True) if rows_r else pd.DataFrame(columns=["protein", "time", "pred_fc"])
    df_pho = pd.concat(rows_pho, ignore_index=True) if rows_pho else pd.DataFrame(
        columns=["protein", "psite", "time", "pred_fc"]
    )

    tp = np.asarray(t_points_p, dtype=np.float64)
    tr = np.asarray(t_points_r, dtype=np.float64)
    tph = np.asarray(t_points_pho, dtype=np.float64)

    if not df_p.empty:
        df_p = df_p[df_p["time"].isin(tp)]
    if not df_r.empty:
        df_r = df_r[df_r["time"].isin(tr)]
    if not df_pho.empty:
        df_pho = df_pho[df_pho["time"].isin(tph)]

    return df_p, df_r, df_pho

def simulate_and_measure(sys, idx, t_points_p, t_points_r, t_points_pho):
    """Simulate mechanistic System and return measured output tables.

    Solves on the union of the observation times at ``EXPORT_SOLVER_SETTINGS`` and applies the observable scales of
    ``observable_scales`` and the system's baseline times.

    Args:
        sys: The network system.
        idx: The state index.
        t_points_p (array-like): Protein observation times.
        t_points_r (array-like): RNA observation times.
        t_points_pho (array-like): Phospho observation times.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: The protein, RNA and phospho tables of
        ``measure_trajectory``.
    """
    times = np.unique(np.concatenate([t_points_p, t_points_r, t_points_pho]).astype(np.float64))
    Y = simulate_diffrax(sys, times, rtol=EXPORT_SOLVER_SETTINGS["rtol"], atol=EXPORT_SOLVER_SETTINGS["atol"],
                         max_steps=EXPORT_SOLVER_SETTINGS["max_steps"])
    return measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho, scales=observable_scales(sys, idx),
                              baseline_times=getattr(sys, "baseline_times", None))


def observable_scales(sys, idx):
    """T1.3: the analytic (s, b) of the current parameters, from a solve on the fit's observation grid; None under
    "fold_change". ``sys.observable_data`` = (loss_data, solver_times) is set by the runner.

    Args:
        sys: The network system.
        idx: The state index.

    Returns:
        dict | None: {series key: (s, b)} from ``observable_scaling.scales_from_trajectory``, or None when
        ``sys.observable_data`` is not set.
    """
    data = getattr(sys, "observable_data", None)
    if data is None:
        return None
    from networkmodel.observable_scaling import scales_from_trajectory

    loss_data, grid = data
    Y = simulate_diffrax(sys, grid, rtol=EXPORT_SOLVER_SETTINGS["rtol"], atol=EXPORT_SOLVER_SETTINGS["atol"],
                         max_steps=EXPORT_SOLVER_SETTINGS["max_steps"])
    return scales_from_trajectory(Y, loss_data, idx)


def simulate_pinn_diffrax(
    sys,
    theta,
    slices,
    pinn_config,
    pinn_spec,
    t_eval,
    rtol=None,
    atol=None,
    max_steps=None,
    solver_name="Kvaerno4",
):
    """Simulate hybrid or pure NeuralODE PINN model with trained neural parameters.

    Experimental path (N12). Without an enabled PINN configuration, or with mode "off", this is
    ``simulate_diffrax``. Mode "hybrid" adds the network's output to the mechanistic RHS; mode "neuralode" uses the
    network alone. Non-finite values of the solution are replaced (NaN and +inf by 1e6, -inf by -1e6).

    Args:
        sys: The network system (initial state ``sys.y0()``).
        theta (array-like): Raw parameter vector: mechanistic part (``pinn_spec.base_size``) and network weights
            (``pinn_spec.nn_slice``).
        slices (dict): {parameter group: slice} of the mechanistic part.
        pinn_config: PINN configuration (enabled, mode, t_scale, y_scale).
        pinn_spec: PINN parameter layout.
        t_eval (array-like): Output times.
        rtol (float | None): Relative tolerance; None uses ``config.ODE_REL_TOL``.
        atol (float | None): Absolute tolerance; None uses ``config.ODE_ABS_TOL``.
        max_steps (int | None): Step limit; None uses ``config.ODE_MAX_STEPS``.
        solver_name (str): Diffrax solver name.

    Returns:
        np.ndarray: The trajectory, one row per time in ``t_eval`` (float64).
    """
    if pinn_config is None or pinn_spec is None or not getattr(pinn_config, "enabled", False):
        return simulate_diffrax(
            sys,
            t_eval,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            solver_name=solver_name,
        )

    mode = str(getattr(pinn_config, "mode", "off")).lower()
    if mode == "off":
        return simulate_diffrax(
            sys,
            t_eval,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            solver_name=solver_name,
        )

    theta = jnp.asarray(theta, dtype=jnp.float64)
    t_eval = jnp.asarray(t_eval, dtype=jnp.float64)
    y0 = jnp.asarray(sys.y0(), dtype=jnp.float64)

    base_theta = theta[: pinn_spec.base_size]
    nn_flat = theta[pinn_spec.nn_slice]
    from experimental.pinn.objective import _rebuild_model  # experimental path only (N12)

    nn_model = _rebuild_model(pinn_spec, nn_flat)

    mech_rhs = None
    if mode == "hybrid":
        mech_rhs = make_networkmodel_rhs(sys, slices)

    def rhs(ti, yi, args):
        """Hybrid or neural RHS on scaled time and state; ``args`` = (mechanistic θ, neural model)."""
        base_theta_arg, nn_model_arg = args

        yi = jnp.asarray(yi, dtype=jnp.float64)
        ti = jnp.asarray(ti, dtype=jnp.float64)

        ti_scaled = ti / float(pinn_config.t_scale)
        yi_scaled = yi / float(pinn_config.y_scale)

        neural = nn_model_arg(ti_scaled, yi_scaled)

        if mode == "hybrid":
            mechanistic = mech_rhs(ti, yi, base_theta_arg)
            return mechanistic + neural

        if mode == "neuralode":
            return neural

        raise ValueError(f"Unsupported pinn mode for simulation: {mode!r}")

    cfg = DiffraxSolverConfig(
        solver_name=solver_name,
        rtol=float(ODE_REL_TOL if rtol is None else rtol),
        atol=float(ODE_ABS_TOL if atol is None else atol),
        max_steps=int(ODE_MAX_STEPS if max_steps is None else max_steps),
        root_max_steps=20,
    )

    term = diffrax.ODETerm(rhs)

    sol = diffrax.diffeqsolve(
        term,
        cfg.solver(),
        t0=t_eval[0],
        t1=t_eval[-1],
        dt0=jnp.maximum((t_eval[-1] - t_eval[0]) / jnp.maximum(t_eval.size - 1, 1), 1e-3),
        y0=y0,
        args=(base_theta, nn_model),
        saveat=diffrax.SaveAt(ts=t_eval),
        stepsize_controller=diffrax.PIDController(
            rtol=cfg.rtol,
            atol=cfg.atol,
        ),
        max_steps=cfg.max_steps,
        throw=False,
    )

    Y = jnp.asarray(sol.ys, dtype=jnp.float64)
    Y = jnp.nan_to_num(Y, nan=1e6, posinf=1e6, neginf=-1e6)

    return np.asarray(Y, dtype=np.float64)


def simulate_pinn_and_measure(
    sys,
    idx,
    theta,
    slices,
    pinn_config,
    pinn_spec,
    t_points_p,
    t_points_r,
    t_points_pho,
):
    """Simulate fitted hybrid/neuralode PINN model and return measured output tables.

    Solves with ``simulate_pinn_diffrax`` on the union of the observation times (rtol 1e-5, atol 1e-7, at most 5000
    steps) and measures with ``measure_trajectory`` without observable scales.

    Args:
        sys: The network system.
        idx: The state index.
        theta (array-like): Raw parameter vector including the network weights.
        slices (dict): {parameter group: slice} of the mechanistic part.
        pinn_config: PINN configuration.
        pinn_spec: PINN parameter layout.
        t_points_p (array-like): Protein observation times.
        t_points_r (array-like): RNA observation times.
        t_points_pho (array-like): Phospho observation times.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: The protein, RNA and phospho tables.
    """
    times = np.unique(np.concatenate([t_points_p, t_points_r, t_points_pho]).astype(np.float64))

    Y = simulate_pinn_diffrax(
        sys=sys,
        theta=theta,
        slices=slices,
        pinn_config=pinn_config,
        pinn_spec=pinn_spec,
        t_eval=times,
        rtol=1e-5,
        atol=1e-7,
        max_steps=5000,
    )

    return measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho)