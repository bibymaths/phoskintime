"""Provide JAX, Diffrax, and JAXopt utilities for scalar networkmodel simulation, multimodal loss evaluation,
parameter projection, and ProjectedGradient optimization.

Main entry points: ``make_networkmodel_rhs`` (the JAX right-hand side of the network model), ``solve_diffrax``
(trajectory with the configured implicit solver, ``networkmodel_solver_config``), ``predict_observables`` (model
observables of every observation row), the data terms ``multimodal_loss_from_trajectory`` (weighted MSE) and
``log_fc_gaussian_nll`` (−log likelihood of ln fold changes), ``make_simple_objective`` (the scalar objective of the
fit, with the prior term), and ``optimize_scalar_objective`` (jaxopt ProjectedGradient). Importing the module enables
JAX float64 and the persistent compilation cache; it runs no optimization and depends on ``networkmodel.config``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from typing import Mapping, Sequence

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
from common.jax_cache import configure_persistent_compilation_cache

# Before any compilation: reuse compiled code across processes (PHOSKINTIME_JAX_CACHE_DIR).
configure_persistent_compilation_cache()
import jax.numpy as jnp
import jaxopt
import diffrax

from config.logconf import setup_logger
from networkmodel.config import RESULTS_DIR

logger = setup_logger(log_dir=RESULTS_DIR)

LAYERS = ("mrna", "protein", "phospho")
ALIASES = {"rna": "mrna", "mrna": "mrna", "protein": "protein", "prot": "protein", "phospho": "phospho",
           "pho": "phospho"}


@dataclass(frozen=True)
class DataMode:
    """Describe which data layers contribute to the scalar loss.

    Attributes:
        available_layers (tuple[str, ...]): The layers with data, in the order mrna, protein, phospho.
        data_mode (str): The layers joined by "+".
        fit_mrna (bool): mRNA data are fitted.
        fit_protein (bool): Protein data are fitted.
        fit_phospho (bool): Phosphosite data are fitted.
    """
    available_layers: tuple[str, ...]
    data_mode: str
    fit_mrna: bool
    fit_protein: bool
    fit_phospho: bool

    @property
    def active_loss_terms(self) -> tuple[str, ...]:
        """Return names of active loss terms.

        Returns:
            tuple[str, ...]: ``"<layer>_loss"`` for every available layer.
        """
        return tuple(f"{layer}_loss" for layer in self.available_layers)

    @property
    def skipped_loss_terms(self) -> tuple[str, ...]:
        """Return names of skipped loss terms.

        Returns:
            tuple[str, ...]: ``"<layer>_loss"`` for every layer of ``LAYERS`` without data.
        """
        return tuple(f"{layer}_loss" for layer in LAYERS if layer not in self.available_layers)


def ensure_jax_float64() -> bool:
    """Enable JAX float64 mode.

    Returns:
        bool: Whether ``jax_enable_x64`` is on afterwards.
    """
    jax.config.update("jax_enable_x64", True)
    return bool(jax.config.jax_enable_x64)


def detect_data_mode(*, mrna=None, protein=None, phospho=None, loss_data: Mapping | None = None,
                     logger_obj=None) -> DataMode:
    """Detect which observed data layers are available.

    With ``loss_data``, a layer is available when its count (n_r, n_p, n_ph) and its observation array (obs_rna,
    obs_prot, obs_pho) are non-empty; otherwise when the given table or array is non-empty. The result is logged.

    Args:
        mrna (pd.DataFrame | array-like | None): mRNA data (used without ``loss_data``).
        protein (pd.DataFrame | array-like | None): Protein data (used without ``loss_data``).
        phospho (pd.DataFrame | array-like | None): Phosphosite data (used without ``loss_data``).
        loss_data (Mapping | None): The precomputed loss arrays; takes precedence over the tables.
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.

    Returns:
        DataMode: The detected mode.

    Raises:
        ValueError: If no layer has data.
    """

    def has_frame(x) -> bool:
        """True for a non-empty DataFrame or array."""
        if x is None:
            return False
        if hasattr(x, "empty"):
            return not bool(x.empty)
        arr = np.asarray(x)
        return arr.size > 0

    if loss_data is not None:
        mrna_on = int(loss_data.get("n_r", len(loss_data.get("obs_rna", [])))) > 0 and len(
            loss_data.get("obs_rna", [])) > 0
        protein_on = int(loss_data.get("n_p", len(loss_data.get("obs_prot", [])))) > 0 and len(
            loss_data.get("obs_prot", [])) > 0
        phospho_on = int(loss_data.get("n_ph", len(loss_data.get("obs_pho", [])))) > 0 and len(
            loss_data.get("obs_pho", [])) > 0
    else:
        mrna_on = has_frame(mrna)
        protein_on = has_frame(protein)
        phospho_on = has_frame(phospho)

    active = tuple(layer for layer, on in (("mrna", mrna_on), ("protein", protein_on), ("phospho", phospho_on)) if on)
    if not active:
        raise ValueError(
            "No PhosKinTime data layers were detected. Provide at least one of mRNA, protein, or phospho data.")
    mode = DataMode(active, "+".join(active), mrna_on, protein_on, phospho_on)
    log = logger_obj or logger
    log.info("[DataMode] Detected data mode: %s", mode.data_mode)
    log.info("[DataMode] Available layers: %s", ", ".join(mode.available_layers))
    log.info("[Objective] Active loss terms: %s", ", ".join(mode.active_loss_terms))
    log.info("[Objective] Skipped loss terms: %s", ", ".join(mode.skipped_loss_terms) or "none")
    return mode


def validate_loss_data(loss_data: Mapping, mode: DataMode) -> None:
    """Validate loss-array presence, shape, and finiteness.

    For every available layer the arrays p_*, t_*, obs_*, w_* (and s_pho for phospho) must exist, be 1-D, finite
    and of equal length.

    Args:
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.

    Raises:
        ValueError: If an array is missing, not 1-D, not finite, or the lengths of a layer differ.
    """
    required = {
        "protein": ("p_prot", "t_prot", "obs_prot", "w_prot"),
        "mrna": ("p_rna", "t_rna", "obs_rna", "w_rna"),
        "phospho": ("p_pho", "s_pho", "t_pho", "obs_pho", "w_pho"),
    }
    for layer in mode.available_layers:
        lengths = []
        for key in required[layer]:
            if key not in loss_data:
                raise ValueError(f"Missing required {layer} loss array '{key}'.")
            arr = np.asarray(loss_data[key])
            if arr.ndim != 1:
                raise ValueError(f"Loss array '{key}' must be one-dimensional, got shape {arr.shape}.")
            if np.any(~np.isfinite(arr.astype(float, copy=False))):
                raise ValueError(f"Loss array '{key}' contains NaN or infinite values.")
            lengths.append(arr.shape[0])
        if len(set(lengths)) != 1:
            raise ValueError(f"{layer} loss arrays have mismatched lengths: {dict(zip(required[layer], lengths))}.")


@dataclass(frozen=True)
class DiffraxSolverConfig:
    """Store Diffrax implicit-solver configuration values.

    Attributes:
        solver_name (str): "Kvaerno4" or "Kvaerno5" (any other name gives Kvaerno4).
        rtol (float): Relative tolerance of the step-size controller and the root finder.
        atol (float): Absolute tolerance of the step-size controller and the root finder.
        max_steps (int): Step limit of the solve.
        root_max_steps (int): Iteration limit of the implicit root finder.
    """
    solver_name: str = "Kvaerno4"
    rtol: float = 1e-6
    atol: float = 1e-6
    max_steps: int = 200000
    root_max_steps: int = 20

    def solver(self):
        """Create the configured Diffrax implicit solver.

        Returns:
            diffrax.AbstractSolver: Kvaerno5 for "kvaerno5" (case-insensitive), else Kvaerno4, each with a VeryChord
            root finder (rtol, atol, kappa 0.01) and ``root_max_steps``.
        """
        name = str(self.solver_name).lower()
        if name == "kvaerno5":
            return diffrax.Kvaerno5(
                root_finder=diffrax.VeryChord(rtol=self.rtol, atol=self.atol, kappa=0.01),
                root_find_max_steps=self.root_max_steps,
            )
        return diffrax.Kvaerno4(
            root_finder=diffrax.VeryChord(rtol=self.rtol, atol=self.atol, kappa=0.01),
            root_find_max_steps=self.root_max_steps,
        )


def _default_rhs(t, y, args):
    """Placeholder RHS used by ``solve_diffrax`` without an ``rhs``: ``base - (0.05 + |base|) * y`` with ``base`` the
    rates resized to the state length."""
    rates = args
    n = y.shape[0]
    base = jnp.resize(rates, (n,))
    return base - (0.05 + jnp.abs(base)) * y


# Optional scalar parameter groups after Dp_i (weight_smoothing_estimate: λ of W and of the TF matrix; LK-1).
AUX_SCALAR_GROUPS = ("lambda_kin", "lambda_tf")


def _unpack_theta_jax(theta, slices):
    """Raw θ -> physical parameter dict (softplus, or exp under parameterisation "log", T1.1).

    Keys: A_i, B_i, C_i, D_i, E_i, c_k, tf_scale, Dp_i, and lambda_kin / lambda_tf when ``slices`` has them; the
    scalar groups are squeezed.
    """
    from networkmodel import parameterisation as P

    scalars = ("tf_scale",) + tuple(k for k in AUX_SCALAR_GROUPS if k in slices)
    if P.is_log():
        return {k: (jnp.squeeze(jnp.exp(theta[slices[k]])) if k in scalars else jnp.exp(theta[slices[k]]))
                for k in ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i") + scalars[1:]}
    aux = {k: jnp.squeeze(jax.nn.softplus(theta[slices[k]])) for k in scalars[1:]}
    return {**aux, 
        "A_i": jax.nn.softplus(theta[slices["A_i"]]),
        "B_i": jax.nn.softplus(theta[slices["B_i"]]),
        "C_i": jax.nn.softplus(theta[slices["C_i"]]),
        "D_i": jax.nn.softplus(theta[slices["D_i"]]),
        "E_i": jax.nn.softplus(theta[slices["E_i"]]),
        "c_k": jax.nn.softplus(theta[slices["c_k"]]),
        "tf_scale": jnp.squeeze(jax.nn.softplus(theta[slices["tf_scale"]])),
        "Dp_i": jax.nn.softplus(theta[slices["Dp_i"]]),
    }


def _flatten_params_for_slices_jax(params, slices):
    """Flatten a parameter dict into one vector by the slice layout; raises ValueError for a missing group or a size
    that does not match its slice."""
    total = max((int(sl.stop) for sl in slices.values()), default=0)
    flat = jnp.zeros(total, dtype=jnp.float64)
    for name, sl in slices.items():
        if name not in params:
            raise ValueError(f"Missing parameter '{name}' for slice-based flattening.")
        values = jnp.ravel(jnp.asarray(params[name], dtype=jnp.float64))
        expected = int(sl.stop) - int(sl.start)
        if values.size != expected:
            raise ValueError(f"Parameter '{name}' has size {values.size}; expected {expected} from slice layout.")
        flat = flat.at[sl].set(values)
    return flat


def _defaults_vector_jax(defaults, slices):
    """Defaults as a float64 vector: None as is, a dict flattened by ``slices`` (required), anything else converted."""
    if defaults is None:
        return None
    if isinstance(defaults, Mapping):
        if slices is None:
            raise ValueError("Dictionary defaults require a slice layout.")
        return _flatten_params_for_slices_jax(defaults, slices)
    return jnp.asarray(defaults, dtype=jnp.float64)


def make_networkmodel_rhs(sys, slices=None, *, model_id=None, drive=None):
    """Build a JAX right-hand side for the current System topology.

    The returned ``rhs(t, y, args)`` evaluates dy/dt of all proteins. ``args`` is a parameter dict, the raw θ (when
    ``slices`` is given; mapped with the parameterisation's transform), or the tuple (c_k, A_i, B_i, C_i, D_i, Dp_i,
    E_i, tf_scale). The kinase drive K(t) is the PCHIP drive of ``networkmodel.kinase_drive``; site inflow is
    ``S = W @ (c_k * K(t))``; mRNA synthesis is modulated by the normalised TF input. With fitted weight smoothing,
    W and the TF matrix are interpolated by lambda_kin / lambda_tf. The state layout and site transitions depend on
    the model code: 2 combinatorial (one state per site subset), 1 sequential (N20), 4 saturating, otherwise
    distributive. ``rhs.rhs_aux(t, y, args)`` returns the intermediates (K_raw, Kt, S_all, P_vec, TF_inputs, synth).

    Args:
        sys: The System (idx, W_global, tf_mat, tf_deg, kin, and optional smoothing_targets and tf_drive).
        slices (dict | None): {parameter group: slice of θ}, needed when ``args`` is a raw θ.
        model_id: model code (0/1/2/4); default the configured MODEL. A rebuild passes the run's own model.
        drive: a networkmodel.kinase_drive.KinaseDrive; default one built from sys.kin with the configured
            drive_extrapolation. A rebuild passes the run's own drive (TIME_RESOLVED_EXPORT).

    Returns:
        Callable: ``rhs(t, y, args) -> dy/dt`` with the attribute ``rhs_aux``.
    """
    from networkmodel.config import MODEL

    idx = sys.idx
    offsets = jnp.asarray(idx.offset_y, dtype=jnp.int32)
    site_offsets = jnp.asarray(idx.offset_s, dtype=jnp.int32)
    n_sites = jnp.asarray(idx.n_sites, dtype=jnp.int32)
    n_states = jnp.asarray(getattr(idx, "n_states", np.ones(idx.N, dtype=np.int32)), dtype=jnp.int32)
    W = jnp.asarray(sys.W_global.toarray(), dtype=jnp.float64)
    TF = jnp.asarray(sys.tf_mat.toarray(), dtype=jnp.float64)
    tf_deg = jnp.asarray(sys.tf_deg, dtype=jnp.float64)
    # weight_smoothing_estimate (LK-1): W(λ) = W + λ_kin (W1 − W), TF(λ) = TF + λ_tf (TF1 − TF), and the TF row
    # normalisation recomputed from TF(λ) (same floor rule as sys.tf_deg).
    _targets = getattr(sys, "smoothing_targets", None)
    W1 = None if _targets is None else jnp.asarray(_targets["W1"].toarray(), dtype=jnp.float64)
    TF1 = None if _targets is None else jnp.asarray(_targets["TF1"].toarray(), dtype=jnp.float64)
    W0 = None if _targets is None else jnp.asarray(_targets["W0"].toarray(), dtype=jnp.float64)
    TF0 = None if _targets is None else jnp.asarray(_targets["TF0"].toarray(), dtype=jnp.float64)
    kin_grid = jnp.asarray(sys.kin.grid, dtype=jnp.float64)
    kin_Kmat = jnp.asarray(sys.kin.Kmat, dtype=jnp.float64)
    driver_map_np = np.full(idx.N, -1, dtype=np.int32)
    for k_name in idx.kinases:
        if k_name in idx.p2i:
            driver_map_np[idx.p2i[k_name]] = idx.k2i[k_name]
    driver_map = jnp.asarray(driver_map_np, dtype=jnp.int32)
    model_id = int(MODEL) if model_id is None else int(model_id)
    N = int(idx.N)
    max_sites = int(np.max(idx.n_sites)) if idx.N else 0
    max_states = int(np.max(getattr(idx, "n_states", np.ones(idx.N, dtype=np.int32)))) if idx.N else 1

    def _params(args):
        """Parameter dict from a dict, a raw θ (with ``slices``) or the 8-tuple of parameter arrays."""
        if isinstance(args, dict):
            return args
        if slices is not None:
            return _unpack_theta_jax(jnp.asarray(args, dtype=jnp.float64), slices)
        c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale = args
        tf_scale = jnp.ravel(tf_scale)[0]
        return {"c_k": c_k, "A_i": A_i, "B_i": B_i, "C_i": C_i, "D_i": D_i, "Dp_i": Dp_i, "E_i": E_i,
                "tf_scale": tf_scale}

    def _synth(Ai, tf_scale, u_raw):
        """Effective mRNA synthesis from A_i, tf_scale and the TF input (squashed to u = u_raw / (1 + |u_raw|))."""
        u = u_raw / (1.0 + jnp.abs(u_raw))
        return jnp.where(
            u >= 0.0,
            Ai * (1.0 + (tf_scale * u) / (1.0 + u + 1e-6)),
            Ai / (1.0 + tf_scale * jnp.abs(u)),
        )

    # Static metadata for compact MODEL == 2 JAX tracing.
    # Do not use global max_states/max_sites loops inside the jitted RHS.
    offsets_list = [int(x) for x in np.asarray(idx.offset_y)]
    site_offsets_list = [int(x) for x in np.asarray(idx.offset_s)]
    n_sites_list = [int(x) for x in np.asarray(idx.n_sites)]
    n_states_list = [
        int(x) for x in np.asarray(
            getattr(idx, "n_states", np.ones(idx.N, dtype=np.int32))
        )
    ]

    # Kinase drive: monotone cubic Hermite (PCHIP) through the knots, held constant outside (N17). The same
    # KinaseDrive coefficients and formula are used by the exports (networkmodel.kinase_drive).
    from networkmodel.kinase_drive import KinaseDrive

    _drive = drive if drive is not None else KinaseDrive(np.asarray(sys.kin.grid, dtype=np.float64),
                                                         np.asarray(sys.kin.Kmat, dtype=np.float64))
    kin_slopes = jnp.asarray(_drive.slopes, dtype=jnp.float64)

    # N31 tf_orphan_policy "data_drive": the activity of these proteins is a PCHIP drive through their own data.
    tf_drive = getattr(sys, "tf_drive", None)
    if tf_drive is not None:
        _tf = KinaseDrive(np.asarray(tf_drive.grid, dtype=np.float64), np.asarray(tf_drive.values, dtype=np.float64))
        tf_index = jnp.asarray(tf_drive.protein_index, dtype=jnp.int32)
        tf_grid = jnp.asarray(tf_drive.grid, dtype=jnp.float64)
        tf_values = jnp.asarray(tf_drive.values, dtype=jnp.float64)
        tf_slopes = jnp.asarray(_tf.slopes, dtype=jnp.float64)

    def _aux(t, y, args):
        """(parameters, intermediates) at (t, y): kinase drive, site inflow, driver activity, TF input, synthesis."""
        par = _params(args)

        K_raw = _drive.evaluate(t, xp=jnp, grid=kin_grid, Kmat=kin_Kmat, slopes=kin_slopes)
        Kt = K_raw * par["c_k"]
        W_eff, TF_eff, deg = W, TF, tf_deg
        if W1 is not None and "lambda_kin" in par:
            W_eff = W0 + par["lambda_kin"] * (W1 - W0)
        if TF1 is not None and "lambda_tf" in par:
            TF_eff = TF0 + par["lambda_tf"] * (TF1 - TF0)
            deg = jnp.sum(jnp.abs(TF_eff), axis=1)
            deg = jnp.where(deg < 1e-12, 1.0, deg)
        S_all = W_eff @ Kt

        p_vals = []
        for i in range(N):
            off = offsets[i]
            drv = driver_map[i]
            if model_id == 2:
                p0 = offsets_list[i] + 1
                nst_i = n_states_list[i]
                total_p = jnp.sum(y[p0:p0 + nst_i])
            else:
                ar = jnp.arange(max_sites, dtype=jnp.int32)
                valid = ar < n_sites[i]
                pos = jnp.minimum(off + 2 + ar, y.shape[0] - 1)
                vals = jnp.where(valid, y[pos], 0.0)
                total_p = y[off + 1] + jnp.sum(vals)
            p_vals.append(jnp.where(drv >= 0, Kt[jnp.maximum(drv, 0)], total_p))
        P_vec = jnp.stack(p_vals) if p_vals else jnp.asarray([], dtype=jnp.float64)
        if tf_drive is not None:
            P_vec = P_vec.at[tf_index].set(_tf.evaluate(t, xp=jnp, grid=tf_grid, Kmat=tf_values, slopes=tf_slopes))
        TF_inputs = (TF_eff @ P_vec) / jnp.maximum(deg, 1e-12)
        synth_vals = [_synth(par["A_i"][i], par["tf_scale"], TF_inputs[i]) for i in range(N)]
        synth = jnp.stack(synth_vals) if synth_vals else jnp.asarray([], dtype=jnp.float64)
        return par, {"K_raw": K_raw, "Kt": Kt, "S_all": S_all, "P_vec": P_vec, "TF_inputs": TF_inputs,
                     "synth": synth}

    def rhs_aux(t, y, args):
        """RHS intermediates at (t, y) (TIME_RESOLVED_EXPORT §1), the one implementation rhs() uses: K_raw (per
        kinase), Kt = c_k·K_raw, S_all = W @ Kt (per site), P_vec (driver activity per protein), TF_inputs and
        synth (effective synthesis A_eff,i(t)) per protein."""
        return _aux(t, y, args)[1]

    def rhs(t, y, args):
        """dy/dt at (t, y) for parameters ``args``."""
        par, aux = _aux(t, y, args)
        S_all, synth_all = aux["S_all"], aux["synth"]

        dy = jnp.zeros_like(y)
        for i in range(N):
            off = offsets[i]
            s_off = site_offsets[i]
            ns = n_sites[i]
            R = y[off]
            synth = synth_all[i]
            dy = dy.at[off].set(synth - par["B_i"][i] * R)
            if model_id == 2:
                # Vectorized combinatorial MODEL == 2 RHS.
                # This avoids Python loops over max_states inside JAX tracing.
                p0 = offsets_list[i] + 1
                s_off_i = site_offsets_list[i]
                ns_i = n_sites_list[i]
                nst_i = n_states_list[i]

                P = y[p0:p0 + nst_i]
                states = jnp.arange(nst_i, dtype=jnp.int32)

                dy_block = jnp.zeros_like(P)

                # Translation feeds only mask 0.
                dy_block = dy_block.at[0].add(
                    par["C_i"][i] * R - par["D_i"][i] * P[0]
                )

                # Site-wise vectorized transitions.
                # Keep loop over sites only; do not loop over states in Python.
                for j in range(ns_i):
                    bit = np.int32(1 << j)
                    flat_j = s_off_i + j

                    bit_set = (states & bit) != 0
                    bit_unset = ~bit_set

                    # Dephosphorylation transition:
                    # m -> m ^ bit for states where bit is set.
                    from_set = jnp.where(bit_set, P, 0.0)
                    to_clear = states ^ bit
                    flux_back = par["E_i"][i] * from_set

                    dy_block = dy_block - flux_back
                    dy_block = dy_block.at[to_clear].add(flux_back)

                    # Per-site loss of the phosphorylated form for states where bit is set (Dp only; N9).
                    decay = par["Dp_i"][flat_j] * from_set
                    dy_block = dy_block - decay

                    # Phosphorylation transition:
                    # m -> m | bit for states where bit is unset.
                    from_unset = jnp.where(bit_unset, P, 0.0)
                    to_set = states | bit
                    flux_fwd = S_all[flat_j] * from_unset

                    dy_block = dy_block - flux_fwd
                    dy_block = dy_block.at[to_set].add(flux_fwd)

                # Protein degradation D_i once per molecule for every phosphorylated state (N9); mask 0
                # already has -D_i * P[0] above. Decay of state m = D_i + sum_{j in m} Dp_i[j].
                dy_block = dy_block - par["D_i"][i] * jnp.where(states > 0, P, 0.0)

                dy = dy.at[p0:p0 + nst_i].add(dy_block)
            elif model_id == 1:
                # Sequential MODEL == 1 (S1/N1): mirrors models.sequential_rhs term by term. Reaction order =
                # residue order of the protein's sites (an assumption; KNOWN_ISSUES N20).
                # States: P0 = y[off + 1] (unphosphorylated), P1..Pns = y[off + 2 ...];
                # step j moves P(j) -> P(j+1) at rate S_all[s_off + j]; E_i dephosphorylates
                # P(j+1) -> P(j); each phospho state decays at Dp_i[s_off + j] + D_i.
                p0 = offsets_list[i] + 1
                base = p0 + 1
                s_off_i = site_offsets_list[i]
                ns_i = n_sites_list[i]
                Ci, Di, Ei = par["C_i"][i], par["D_i"][i], par["E_i"][i]
                P0 = y[p0]
                if ns_i == 0:
                    dy = dy.at[p0].set(Ci * R - Di * P0)
                else:
                    k0 = S_all[s_off_i]
                    dy = dy.at[p0].set(Ci * R - Di * P0 - k0 * P0 + Ei * y[base])
                    for j in range(ns_i):
                        Pj = y[base + j]
                        P_prev = P0 if j == 0 else y[base + j - 1]
                        k_in = S_all[s_off_i + j]
                        Dpj = par["Dp_i"][s_off_i + j]
                        if j < ns_i - 1:
                            k_out = S_all[s_off_i + j + 1]
                            dy = dy.at[base + j].set(k_in * P_prev + Ei * y[base + j + 1] - (k_out + Ei + Dpj + Di) * Pj)
                        else:
                            dy = dy.at[base + j].set(k_in * P_prev - (Ei + Dpj + Di) * Pj)
            else:
                P = y[off + 1]
                ar = jnp.arange(max_sites, dtype=jnp.int32)
                valid = ar < ns
                site_pos = jnp.minimum(off + 2 + ar, y.shape[0] - 1)
                flat_pos = jnp.minimum(s_off + ar, S_all.shape[0] - 1)
                site_y = jnp.where(valid, y[site_pos], 0.0)
                s_rates = jnp.where(valid, S_all[flat_pos], 0.0)
                dp = jnp.where(valid, par["Dp_i"][flat_pos], 0.0)
                if model_id == 4:
                    fwd = (s_rates * P) / (1.0 + P)
                    trans = (par["C_i"][i] * R) / (1.0 + R)
                else:
                    fwd = s_rates * P
                    trans = par["C_i"][i] * R
                back = par["E_i"][i] * site_y
                site_dy = fwd - (par["E_i"][i] + dp + par["D_i"][i]) * site_y
                dy = dy.at[site_pos].add(jnp.where(valid, site_dy, 0.0))
                dy = dy.at[off + 1].set(trans - par["D_i"][i] * P - jnp.sum(fwd) + jnp.sum(back))
        return dy

    rhs.rhs_aux = rhs_aux
    return rhs


def networkmodel_solver_config() -> DiffraxSolverConfig:
    """The one networkmodel solver configuration (N5): ``[networkmodel.solver]`` tolerances and max_steps,
    used by the fit, the export, the steady-state run, sensitivity and the posterior/profile rebuild.

    Returns:
        DiffraxSolverConfig: Kvaerno4 with ``config.ODE_REL_TOL``, ``ODE_ABS_TOL`` and ``ODE_MAX_STEPS``.
    """
    from networkmodel.config import ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL

    return DiffraxSolverConfig(solver_name="Kvaerno4", rtol=float(ODE_REL_TOL), atol=float(ODE_ABS_TOL),
                               max_steps=int(ODE_MAX_STEPS))


def solve_diffrax(y0, t_eval, params=None, rhs=None, config: DiffraxSolverConfig | None = None,
                  return_stats: bool = False, adjoint: str | None = None):
    """Solve an ODE trajectory with Diffrax

    ``adjoint="forward"`` (diffrax ForwardMode) is for second derivatives (the empirical-Bayes Laplace step): same
    solve, forward-mode differentiation only. Default: diffrax's own (reverse mode).

    ``return_stats=True`` (DECISIONS_C1 item 6) also returns the solver statistics: num_steps, num_accepted_steps,
    num_rejected_steps, max_steps, max_steps_fraction, solver, rtol, atol (eager calls only; the trajectory is the
    same solve).

    The solve runs from ``t_eval[0]`` to ``t_eval[-1]`` with a PID step-size controller and saves at ``t_eval``.

    Args:
        y0 (array-like): Initial state.
        t_eval (array-like): Strictly increasing, non-empty 1-D output times (may be traced).
        params (array-like | tuple | list | dict | None): The RHS arguments, converted to float64; None gives ones.
        rhs (Callable | None): ``rhs(t, y, args)``; None uses a placeholder RHS.
        config (DiffraxSolverConfig | None): Solver settings; None uses the class defaults.
        return_stats (bool): Also return the solver statistics.
        adjoint (str | None): None (diffrax default) or "forward".

    Returns:
        jax.Array | tuple[jax.Array, dict]: The trajectory (one row per time), and the statistics with
        ``return_stats``.

    Raises:
        ValueError: If ``t_eval`` is empty, not 1-D or not increasing, ``adjoint`` is unknown, or the solution has
            the wrong number of rows.
        RuntimeError: If diffrax raises during the solve.
    """
    ensure_jax_float64()
    cfg = config or DiffraxSolverConfig()

    if not isinstance(t_eval, jax.core.Tracer):
        ts_np = np.asarray(t_eval, dtype=np.float64)
        if ts_np.ndim != 1 or ts_np.size == 0:
            raise ValueError("t_eval must be a non-empty one-dimensional time grid.")
        if ts_np.size > 1 and np.any(np.diff(ts_np) <= 0.0):
            raise ValueError("t_eval must be strictly increasing for the Diffrax solver.")

    # Use jax.numpy throughout in the solve path; t_eval may be a tracer.
    ts = jnp.asarray(t_eval, dtype=jnp.float64)

    if ts.ndim != 1 or ts.size == 0:
        raise ValueError("t_eval must be a non-empty one-dimensional time grid.")

    y0_j = jnp.asarray(y0, dtype=jnp.float64)
    if params is None:
        params = jnp.ones(max(1, y0_j.size), dtype=jnp.float64)
    if isinstance(params, (tuple, list)):
        args = tuple(jnp.asarray(x, dtype=jnp.float64) for x in params)
    elif isinstance(params, dict):
        args = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in params.items()}
    else:
        args = jnp.asarray(params, dtype=jnp.float64)

    term = diffrax.ODETerm(rhs or _default_rhs)
    if adjoint not in (None, "forward"):
        raise ValueError(f"adjoint must be None or 'forward', got {adjoint!r}")
    extra = {} if adjoint is None else {"adjoint": diffrax.ForwardMode()}
    try:
        sol = diffrax.diffeqsolve(
            term,
            cfg.solver(),
            t0=ts[0],
            t1=ts[-1],
            dt0=jnp.maximum((ts[-1] - ts[0]) / jnp.maximum(ts.size - 1, 1), 1e-3),
            y0=y0_j,
            args=args,
            saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=diffrax.PIDController(rtol=cfg.rtol, atol=cfg.atol),
            max_steps=cfg.max_steps,
            **extra,
        )
    except Exception as exc:
        raise RuntimeError(f"Diffrax solver failed with {cfg.solver_name}: {exc}") from exc

    ys = jnp.asarray(sol.ys, dtype=jnp.float64)
    if ys.shape[0] != ts.shape[0]:
        raise ValueError(f"Diffrax returned invalid shape {ys.shape}; expected first dimension {ts.shape[0]}.")
    if return_stats:
        st = sol.stats
        n = int(st["num_steps"])
        stats = {"num_steps": n, "num_accepted_steps": int(st["num_accepted_steps"]),
                 "num_rejected_steps": int(st["num_rejected_steps"]), "max_steps": int(cfg.max_steps),
                 "max_steps_fraction": n / float(cfg.max_steps), "solver": cfg.solver_name,
                 "rtol": float(cfg.rtol), "atol": float(cfg.atol)}
        return ys, stats
    return ys


def _extract_offsets(prot_map):
    """(offsets, counts) columns of ``prot_map`` (shape (N, 2), or a flat offset/count sequence)."""
    pm = jnp.asarray(prot_map, dtype=jnp.int32)
    if pm.ndim == 1:
        # flat encoding: [offset0, count0, offset1, count1, ...]
        pm = pm.reshape(-1, 2)
    if pm.ndim != 2 or pm.shape[1] < 2:
        raise ValueError(
            f"prot_map must be shape (N, 2) with columns [offset, count], got shape {pm.shape}."
        )
    return pm[:, 0], pm[:, 1]


def _safe_fold_change(values, base_values):
    """Model fold change (shared definition: networkmodel.baselines.model_fold_change; N7)"""
    from networkmodel.baselines import model_fold_change

    return model_fold_change(values, base_values, xp=jnp)


def _global_networkmodel_observable(Y, offsets, counts, n_sites, protein_idx, time_idx, *, layer, site_idx=None,
                                    base_idx=0, layout="standard", max_count=1,
                                   normalise=True):
    """One observable of the network layout: its fold change against the baseline time, or (``normalise=False``, T1.3
    analytic scaling) the unnormalised value h."""
    fold = _safe_fold_change if normalise else (lambda value, _base: value)
    off = offsets[protein_idx]
    count = counts[protein_idx]
    t = time_idx
    b = jnp.asarray(base_idx, dtype=jnp.int32)

    if layer == "mrna":
        return fold(Y[t, off], Y[b, off])

    if layout == "combinatorial":
        ar = jnp.arange(max_count, dtype=jnp.int32)
        valid_state = ar < count
        state_positions = jnp.minimum(off + 1 + ar, Y.shape[1] - 1)
        states_t = jnp.where(valid_state, Y[t, state_positions], 0.0)
        states_b = jnp.where(valid_state, Y[b, state_positions], 0.0)
        if layer == "protein":
            return fold(jnp.sum(states_t), jnp.sum(states_b))
        site = jnp.asarray(0 if site_idx is None else site_idx, dtype=jnp.int32)
        valid_site = site < n_sites[protein_idx]
        bit_mask = jnp.where(valid_state, ((ar >> site) & 1).astype(jnp.float64), 0.0)
        pho_t = jnp.sum(states_t * bit_mask)
        pho_b = jnp.sum(states_b * bit_mask)
        return jnp.where(valid_site, fold(pho_t, pho_b), 0.0)

    # Standard/sequential global layout: mRNA at offset, unphosphorylated protein
    # at offset+1, and phospho state s at offset+2+s.
    if layer == "protein":
        ar = jnp.arange(max_count + 1, dtype=jnp.int32)
        valid_state = ar < (count + 1)
        positions = jnp.minimum(off + 1 + ar, Y.shape[1] - 1)
        total_t = jnp.sum(jnp.where(valid_state, Y[t, positions], 0.0))
        total_b = jnp.sum(jnp.where(valid_state, Y[b, positions], 0.0))
        return fold(total_t, total_b)

    site = jnp.asarray(0 if site_idx is None else site_idx, dtype=jnp.int32)
    if layout == "sequential":
        # N20: state k (k+1 sites phosphorylated, in site order) contains site j iff k >= j, so the
        # occupancy of site j is the sum of states j..n-1.
        ar = jnp.arange(max_count, dtype=jnp.int32)
        valid = (ar >= site) & (ar < count)
        positions = jnp.minimum(off + 2 + ar, Y.shape[1] - 1)
        pred = jnp.sum(jnp.where(valid, Y[t, positions], 0.0))
        base = jnp.sum(jnp.where(valid, Y[b, positions], 0.0))
        return fold(pred, base)
    pred = Y[t, off + 2 + site]
    base = Y[b, off + 2 + site]
    return fold(pred, base)


OBS_KEYS = {"protein": "prot", "mrna": "rna", "phospho": "pho"}


def predict_observables(Y, loss_data: Mapping, mode: DataMode, *, networkmodel_layout: bool = False):
    """{modality: (pred, obs, w)} of the active modalities, in the order protein, mRNA, phospho: the model observable
    of every observation row (fold change against the baseline time, or the T1.3 analytic scaling), the observed value
    and the row weight. The one place observables are computed; the loss reducers (multimodal_loss_from_trajectory:
    weighted MSE; log_fc_gaussian_nll: −log likelihood of ln fold changes) work on its output (LK-1 seam).

    Without ``networkmodel_layout`` the prediction is the raw state at the row's position (no fold change).

    Args:
        Y (jax.Array): Trajectory, one row per solver time.
        loss_data (Mapping): The loss arrays (prot_map, p_*, t_*, s_pho, obs_*, w_*, baseline indices, layout).
        mode (DataMode): The fitted layers.
        networkmodel_layout (bool): Use the network state layout and fold changes.

    Returns:
        dict: {"protein" | "mrna" | "phospho": (pred, obs, w)} as JAX arrays.

    Raises:
        ValueError: If an observable scaling other than "fold_change" is used without the networkmodel layout.
    """
    prot_map = jnp.asarray(loss_data["prot_map"], dtype=jnp.int32)
    offsets, counts = _extract_offsets(prot_map)
    layout = str(loss_data.get("state_layout", "standard"))
    n_sites = jnp.asarray(loss_data.get("n_sites", counts), dtype=jnp.int32)
    max_count = int(np.max(np.asarray(loss_data["prot_map"], dtype=np.int32)[:, 1])) if len(
        loss_data["prot_map"]) else 1
    # T1.3: "fold_change" (default) or an analytic scale (and offset) per observable series.
    scaling = str(loss_data.get("observable_scaling", "fold_change"))
    if scaling != "fold_change" and not networkmodel_layout:
        raise ValueError("observable_scaling other than 'fold_change' needs the networkmodel layout")

    def _scaled(modality, h, obs, w):
        """s·h + b per series with the analytic scale/offset of ``observable_scaling.series_scales``."""
        from networkmodel.observable_scaling import series_ids, series_scales

        ids, keys = series_ids(loss_data, modality)
        s_j, b_j = series_scales(h, obs, w, ids, len(keys), scaling, xp=jnp)
        return s_j[ids] * h + b_j[ids]

    out = {}
    if mode.fit_protein:
        p = jnp.asarray(loss_data["p_prot"], dtype=jnp.int32)
        t = jnp.asarray(loss_data["t_prot"], dtype=jnp.int32)
        obs = jnp.asarray(loss_data["obs_prot"], dtype=jnp.float64)
        w = jnp.asarray(loss_data["w_prot"], dtype=jnp.float64)
        if networkmodel_layout:
            base_idx = int(loss_data.get("prot_base_idx", 0))
            pred = jax.vmap(lambda pi, ti: _global_networkmodel_observable(
                Y, offsets, counts, n_sites, pi, ti, layer="protein", base_idx=base_idx, layout=layout,
                max_count=max_count, normalise=scaling == "fold_change"
            ))(p, t)
            if scaling != "fold_change":
                pred = _scaled("protein", pred, obs, w)
        else:
            pred = Y[t, offsets[p] + 1]
        out["protein"] = (pred, obs, w)
    if mode.fit_mrna:
        p = jnp.asarray(loss_data["p_rna"], dtype=jnp.int32)
        t = jnp.asarray(loss_data["t_rna"], dtype=jnp.int32)
        obs = jnp.asarray(loss_data["obs_rna"], dtype=jnp.float64)
        w = jnp.asarray(loss_data["w_rna"], dtype=jnp.float64)
        if networkmodel_layout:
            base_idx = int(loss_data.get("rna_base_idx", 0))
            pred = jax.vmap(lambda pi, ti: _global_networkmodel_observable(
                Y, offsets, counts, n_sites, pi, ti, layer="mrna", base_idx=base_idx, layout=layout,
                max_count=max_count, normalise=scaling == "fold_change"
            ))(p, t)
            if scaling != "fold_change":
                pred = _scaled("rna", pred, obs, w)
        else:
            pred = Y[t, offsets[p]]
        out["mrna"] = (pred, obs, w)
    if mode.fit_phospho:
        p = jnp.asarray(loss_data["p_pho"], dtype=jnp.int32)
        s = jnp.asarray(loss_data["s_pho"], dtype=jnp.int32)
        t = jnp.asarray(loss_data["t_pho"], dtype=jnp.int32)
        obs = jnp.asarray(loss_data["obs_pho"], dtype=jnp.float64)
        w = jnp.asarray(loss_data["w_pho"], dtype=jnp.float64)
        if networkmodel_layout:
            base_idx = int(loss_data.get("pho_base_idx", 0))
            pred = jax.vmap(lambda pi, si, ti: _global_networkmodel_observable(
                Y, offsets, counts, n_sites, pi, ti, layer="phospho", site_idx=si, base_idx=base_idx, layout=layout,
                max_count=max_count, normalise=scaling == "fold_change"
            ))(p, s, t)
            if scaling != "fold_change":
                pred = _scaled("phospho", pred, obs, w)
        else:
            pred = Y[t, offsets[p] + 2 + s]
        out["phospho"] = (pred, obs, w)
    return out


def _weighted_mse(pred, obs, w):
    """Σ w (pred − obs)² / max(Σ w, 1)."""
    return jnp.sum(w * (pred - obs) ** 2) / jnp.maximum(jnp.sum(w), 1.0)


def multimodal_loss_from_trajectory(Y, loss_data: Mapping, mode: DataMode, weights: Mapping[str, float] | None = None,
                                    *, networkmodel_layout: bool = False):
    """Weighted multimodal loss Σ_m λ_m · MSE_m (observation_model "linear_fc_mse", the legacy data term) and the
    per-modality MSE breakdown, from predict_observables.

    Each MSE_m is Σ w (pred − obs)² / max(Σ w, 1). λ_m comes from ``weights`` ("protein", "mrna" or "rna",
    "phospho"; default 1.0).

    Args:
        Y (jax.Array): Trajectory, one row per solver time.
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.
        weights (Mapping[str, float] | None): The λ_m.
        networkmodel_layout (bool): Passed to ``predict_observables``.

    Returns:
        tuple[jax.Array, dict]: The total and {modality: MSE_m}.
    """
    weights = weights or {}
    total = jnp.asarray(0.0, dtype=jnp.float64)
    breakdown = {}
    for m, (pred, obs, w) in predict_observables(Y, loss_data, mode, networkmodel_layout=networkmodel_layout).items():
        loss = _weighted_mse(pred, obs, w)
        lam = weights.get("protein", 1.0) if m == "protein" else (
            weights.get("mrna", weights.get("rna", 1.0)) if m == "mrna" else weights.get("phospho", 1.0))
        total = total + float(lam) * loss
        breakdown[m] = loss
    return total, breakdown


OBSERVATION_MODELS = ("linear_fc_mse", "log_fc_gaussian")
from networkmodel.noise import NOISE_SIGMA_MODES  # noqa: E402  ("estimated", "fixed"; the one noise definition)

SIGMA_FLOOR = 1e-12  # profiled_log_fc_gaussian_nll: σ̂_m >= this (RSS_m / n_m >= 1e-24), so ln RSS stays finite


def likelihood_rows(loss_data: Mapping, mode: DataMode, weights: Mapping[str, float] | None = None) -> dict:
    """Static row selection of the log_fc_gaussian likelihood, per modality with data and λ_m > 0: the rows with
    weight > 0, without baseline rows whose observed fold change is exactly 1 (the model observable is 1 there by
    construction; the n_eff rule, utils.n_eff_per_modality). {modality: {"index", "z" = ln obs, "w", "n",
    "sum_log_w"}}. An observed value <= 0 or not finite on a kept row is an error (a log fold change needs obs > 0).

    Args:
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.
        weights (Mapping[str, float] | None): The λ_m (keys "protein", "rna", "phospho").

    Returns:
        dict: The selection per modality as above.

    Raises:
        ValueError: If a kept observed value is <= 0 or not finite.
    """
    weights = weights or {}
    out = {}
    for m, key, base, wkey in (("protein", "prot", "prot_base_idx", "protein"), ("mrna", "rna", "rna_base_idx", "rna"),
                               ("phospho", "pho", "pho_base_idx", "phospho")):
        if not getattr(mode, f"fit_{m}", False) or float(weights.get(wkey, weights.get(m, 1.0))) == 0.0:
            continue
        t = np.asarray(loss_data[f"t_{key}"])
        obs = np.asarray(loss_data[f"obs_{key}"], dtype=float)
        w = np.asarray(loss_data.get(f"w_{key}", np.ones_like(obs)), dtype=float)
        keep = (w > 0) & ~((t == int(loss_data.get(base, 0))) & (obs == 1.0))
        idx = np.flatnonzero(keep)
        if np.any(~np.isfinite(obs[idx]) | (obs[idx] <= 0.0)):
            raise ValueError(f"observation_model 'log_fc_gaussian': modality {m} has observed fold changes <= 0 or not "
                             "finite; a log fold change needs positive values.")
        out[m] = {"index": idx, "z": np.log(obs[idx]), "w": w[idx], "n": int(idx.size),
                  "sum_log_w": float(np.sum(np.log(w[idx])))}
    return out


def log_fc_gaussian_nll(preds: Mapping, rows: Mapping, *, noise_sigma: str = "fixed", noise_delta=None):
    """−log likelihood of the ln fold changes (observation_model "log_fc_gaussian"; LK-1, T1.4 memo §2).

    z_r = ln obs_r, ẑ_r = ln pred_r (pred floored at baselines.FC_FLOOR), z_r ~ N(ẑ_r, σ_m² / w_r) per modality m,
    with σ_m = ``noise_delta[m]`` (a number, or a traced value: the estimated σ_m of θ, or LK-2's sample):
    NLL_m = n_m ln σ_m + RSS_m/(2σ_m²) + (n_m/2) ln 2π − ½ Σ ln w_r, RSS_m = Σ_r w_r (z_r − ẑ_r)². Both noise
    treatments (``networkmodel.noise``: "estimated", σ_m a parameter of θ; "fixed", σ_m = δ_m) evaluate this form.
    Returns (total, breakdown): ``breakdown[m]`` = NLL_m, sigma_<m>, rss_<m>, n_<m>. Modalities without predictions or
    kept rows are skipped.

    Args:
        preds (Mapping): Output of ``predict_observables``.
        rows (Mapping): Output of ``likelihood_rows``.
        noise_sigma (str): "estimated" or "fixed" (both take σ_m from ``noise_delta``).
        noise_delta (Mapping | None): {modality: σ_m}.

    Returns:
        tuple[jax.Array, dict]: The total NLL and the breakdown.

    Raises:
        ValueError: If ``noise_sigma`` is unknown (the former "profiled" closed form is
            ``profiled_log_fc_gaussian_nll``, an analysis helper, not a noise treatment of the problem).
    """
    if noise_sigma not in NOISE_SIGMA_MODES:
        raise ValueError(f"noise_sigma must be one of {NOISE_SIGMA_MODES}, got {noise_sigma!r}")
    return _log_fc_gaussian(preds, rows, sigma=noise_delta or {})


def profiled_log_fc_gaussian_nll(preds: Mapping, rows: Mapping):
    """The minimum over σ_m of ``log_fc_gaussian_nll`` (no σ prior) in closed form: σ̂_m² = RSS_m / n_m (floored at
    ``SIGMA_FLOOR``²), NLL_m = (n_m/2)·ln(RSS_m/n_m) + (n_m/2)·(1 + ln 2π) − ½ Σ ln w_r.

    Analysis helper (entry checks, tests): the problem's objective estimates σ_m as parameters
    (``networkmodel.noise``); its data-only minimum over σ_m equals this value.

    Args:
        preds (Mapping): Output of ``predict_observables``.
        rows (Mapping): Output of ``likelihood_rows``.

    Returns:
        tuple[jax.Array, dict]: The total NLL and the breakdown (as ``log_fc_gaussian_nll``).
    """
    return _log_fc_gaussian(preds, rows, sigma=None)


def _log_fc_gaussian(preds: Mapping, rows: Mapping, *, sigma):
    """``log_fc_gaussian_nll`` with σ_m from ``sigma`` (a mapping), or profiled in closed form (``sigma`` None)."""
    from networkmodel.baselines import FC_FLOOR

    total = jnp.asarray(0.0, dtype=jnp.float64)
    breakdown = {}
    log2pi = float(np.log(2.0 * np.pi))
    for m, r in rows.items():
        if m not in preds or r["n"] == 0:
            continue
        pred = preds[m][0][jnp.asarray(r["index"], dtype=jnp.int32)]
        resid = jnp.asarray(r["z"], dtype=jnp.float64) - jnp.log(jnp.maximum(pred, FC_FLOOR))
        rss = jnp.sum(jnp.asarray(r["w"], dtype=jnp.float64) * resid ** 2)
        n = float(r["n"])
        if sigma is None:
            var = jnp.maximum(rss / n, SIGMA_FLOOR ** 2)
            nll = 0.5 * n * jnp.log(var) + 0.5 * n * (1.0 + log2pi) - 0.5 * r["sum_log_w"]
            sig = jnp.sqrt(var)
        else:  # σ_m given (a number, or a traced value: θ's estimated σ_m or LK-2's sample)
            sig = jnp.asarray(sigma[m], dtype=jnp.float64)
            nll = n * jnp.log(sig) + rss / (2.0 * sig * sig) + 0.5 * n * log2pi - 0.5 * r["sum_log_w"]
        total = total + nll
        breakdown[m] = nll
        breakdown[f"sigma_{m}"] = sig
        breakdown[f"rss_{m}"] = rss
        breakdown[f"n_{m}"] = jnp.asarray(n, dtype=jnp.float64)
    return total, breakdown


def project_simplex(x):
    """Project a vector onto the probability simplex.

    Euclidean projection by the sort-based threshold: ``max(x − θ, 0)`` with θ chosen so the result sums to 1.

    Args:
        x (array-like): 1-D vector.

    Returns:
        jax.Array: The projected vector (float64).
    """
    x = jnp.asarray(x, dtype=jnp.float64)
    u = jnp.sort(x)[::-1]
    cssv = jnp.cumsum(u) - 1.0
    ind = jnp.arange(1, x.size + 1, dtype=jnp.float64)
    cond = u - cssv / ind > 0
    rho = jnp.sum(cond) - 1
    theta = cssv[rho] / (rho + 1.0)
    return jnp.maximum(x - theta, 0.0)


def project_alpha_blocks(alpha, block_ids):
    """Project alpha blocks onto per-block simplexes.

    Args:
        alpha (array-like): 1-D vector.
        block_ids (array-like): Block id of each entry; each block is projected with ``project_simplex``.

    Returns:
        jax.Array: The projected vector.
    """
    a = jnp.asarray(alpha, dtype=jnp.float64)
    bids = np.asarray(block_ids)
    out = []
    for b in np.unique(bids):
        idxs = np.where(bids == b)[0]
        out.append((idxs, project_simplex(a[idxs])))
    res = a
    for idxs, vals in out:
        res = res.at[jnp.asarray(idxs)].set(vals)
    return res


def project_beta_blocks(beta, block_ids, lower=-4.0, upper=4.0):
    """Shift beta blocks toward a per-block sum of one within ``[lower, upper]``.

    Per block: add the same shift so the values sum to 1, clip to ``[lower, upper]``, then redistribute the remaining
    difference over the entries with room left, eight times. Values may be negative (not a simplex projection), and
    the sum is not guaranteed to reach 1 exactly.

    Args:
        beta (array-like): 1-D vector.
        block_ids (array-like): Block id of each entry.
        lower (float): Lower bound of every entry.
        upper (float): Upper bound of every entry.

    Returns:
        jax.Array: The adjusted vector.
    """
    b = jnp.asarray(beta, dtype=jnp.float64)
    bids = np.asarray(block_ids)
    res = b
    for block in np.unique(bids):
        idxs_np = np.where(bids == block)[0]
        idxs = jnp.asarray(idxs_np)
        vals = res[idxs]
        vals = vals + (1.0 - jnp.sum(vals)) / vals.size
        vals = jnp.clip(vals, lower, upper)
        for _ in range(8):
            residual = 1.0 - jnp.sum(vals)
            room = jnp.where(residual >= 0, upper - vals, vals - lower)
            mask = room > 1e-12
            share = residual / jnp.maximum(jnp.sum(mask), 1)
            vals = jnp.where(mask, jnp.clip(vals + share, lower, upper), vals)
        res = res.at[idxs].set(vals)
    return res


def project_bounds(theta, lower, upper, fixed_mask=None, fixed_values=None):
    """Project parameters onto bounds and fixed values.

    Args:
        theta (array-like): Raw parameter vector.
        lower (array-like): Lower bounds.
        upper (array-like): Upper bounds.
        fixed_mask (array-like | None): Coordinates set to ``fixed_values`` after clipping.
        fixed_values (array-like | None): Values of the fixed coordinates.

    Returns:
        jax.Array: ``theta`` clipped into the box, with the fixed coordinates replaced.
    """
    clipped = jnp.clip(jnp.asarray(theta, dtype=jnp.float64), jnp.asarray(lower, dtype=jnp.float64),
                       jnp.asarray(upper, dtype=jnp.float64))
    if fixed_mask is not None:
        clipped = jnp.where(jnp.asarray(fixed_mask, dtype=bool), jnp.asarray(fixed_values, dtype=jnp.float64), clipped)
    return clipped


@dataclass
class JaxoptResult:
    """Store scalar JAXopt optimization outputs.

    Attributes:
        X (np.ndarray): Solution vectors.
        F (np.ndarray): Objective values.
        objective_value (float): The final objective.
        params (np.ndarray): The optimized parameter vector.
        state (object): The jaxopt state.
        data_mode (DataMode): The fitted layers.
        loss_breakdown (dict): Per-term objective values.
        optimizer (str): Optimizer label.
    """
    X: np.ndarray
    F: np.ndarray
    objective_value: float
    params: np.ndarray
    state: object
    data_mode: DataMode
    loss_breakdown: dict
    optimizer: str = "jaxopt.ProjectedGradient"


def optimize_scalar_objective(objective_fun, theta0, lower, upper, *, maxiter=20000, tol=1e-6, fixed_mask=None,
                              fixed_values=None, logger_obj=None, verbose=0):
    """Optimize a scalar objective with jaxopt.ProjectedGradient.

    The projection is ``project_bounds`` (box, then fixed values); the step size comes from a backtracking line search
    (at most 30 steps per iteration). The start is ``theta0`` projected.

    Args:
        objective_fun (Callable): Scalar JAX objective of the raw parameter vector.
        theta0 (array-like): Raw start vector.
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        maxiter (int): Iteration limit.
        tol (float): jaxopt tolerance.
        fixed_mask (array-like | None): Fixed coordinates.
        fixed_values (array-like | None): Values of the fixed coordinates.
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.
        verbose: jaxopt per-iteration printing (0 = off). Printing is a host callback, and JAX does
            not write executables with host callbacks to the persistent compilation cache.

    Returns:
        tuple[np.ndarray, object, float]: The optimized parameters, the jaxopt state and the final objective.

    Raises:
        RuntimeError: If jaxopt raises or the final objective is not finite.
    """
    ensure_jax_float64()
    log = logger_obj or logger
    log.info("[Optimizer] Selected optimizer backend: jaxopt.ProjectedGradient")
    log.info(
        "[Constraints] Kinetic parameters use bound projection; fixed parameters are restored after each projection.")
    lower_j = jnp.asarray(lower, dtype=jnp.float64)
    upper_j = jnp.asarray(upper, dtype=jnp.float64)
    fixed_mask_j = None if fixed_mask is None else jnp.asarray(fixed_mask, dtype=bool)
    fixed_values_j = None if fixed_values is None else jnp.asarray(fixed_values, dtype=jnp.float64)

    def projection(x, hyperparams):
        """``project_bounds`` with the box from ``hyperparams`` and the fixed coordinates."""
        lo, hi = hyperparams
        return project_bounds(x, lo, hi, fixed_mask_j, fixed_values_j)

    # Wrap objective to track best value and detect oscillation via a
    # decreasing stepsize schedule. fun_min_decrease_factor stops iteration
    # when the relative improvement over a window falls below the threshold,
    # which is exactly the oscillation / plateau signature.
    solver = jaxopt.ProjectedGradient(
        objective_fun, projection,
        value_and_grad=False,
        has_aux=False,
        stepsize=0.0,  # 0.0 = backtracking line search
        maxiter=maxiter,
        maxls=30,  # max line search steps per iteration
        tol=tol,
        verbose=verbose,
        implicit_diff=True,
        jit=True,
    )
    init = project_bounds(theta0, lower_j, upper_j, fixed_mask_j, fixed_values_j)
    try:
        params, state = solver.run(init, hyperparams_proj=(lower_j, upper_j))
    except Exception as exc:
        msg = f"JAXopt failed: {exc}"
        log.error(msg)
        logging.getLogger().error(msg)
        raise RuntimeError(msg) from exc
    val = objective_fun(params)
    val_f = float(val)
    if not np.isfinite(val_f):
        msg = f"JAXopt failed: non-finite final objective {val_f}"
        log.error(msg)
        logging.getLogger().error(msg)
        raise RuntimeError(msg)
    try:
        grad_norm = float(jnp.linalg.norm(jax.grad(objective_fun)(params)))
    except Exception:
        grad_norm = float("nan")
    log.info(
        "[Optimizer] Convergence status: iterations=%s final_objective=%.8g grad_norm=%.8g",
        getattr(state, "iter_num", "unknown"),
        val_f,
        grad_norm,
    )
    return np.asarray(params), state, val_f


def prior_term_from_theta(prior, theta, slices, rates=None):
    """The PRIOR-A/B prior term at raw θ: model parameters through the slices (softplus); fitted prior
    hyperparameters (c_k pooling fixed_tau: exp(mu)) on the tail of θ after the model block (softplus).

    "softplus" here is the parameterisation's transform: exp under parameterisation "log" (T1.1).

    Args:
        prior (networkmodel.priors.Prior): The prior.
        theta (array-like): Raw parameter vector.
        slices (dict): {parameter group: slice of θ}.
        rates (jax.Array | None): The physical model parameters in slice order, if already computed.

    Returns:
        jax.Array | None: ``prior.term`` at the physical values.
    """
    theta = jnp.asarray(theta, dtype=jnp.float64)
    if rates is None:
        rates = _flatten_params_for_slices_jax(_unpack_theta_jax(theta, slices), slices)
    if not prior.n_hyper:
        return prior.term(rates)
    n_model = max(int(sl.stop) for sl in slices.values())
    from networkmodel import parameterisation as P

    return prior.term(rates, P.to_physical_jax(theta[n_model:n_model + prior.n_hyper]))


def network_steady_state(rhs, params, guess, *, t0, tol: float | None = None):
    """Rest point of the network RHS with the drive held at its value at ``t0`` (the pre-stimulus drive), as a function
    of ``params`` (theta or a parameter dict/tuple), with implicit gradients (T1.2). NaN if not accepted.

    Args:
        rhs (Callable): ``rhs(t, y, params)``.
        params: The RHS arguments.
        guess (array-like): Newton start.
        t0 (float): Time at which the drive is held.
        tol (float | None): Acceptance tolerance; None uses ``common.initial_conditions.STEADY_STATE_TOL``.

    Returns:
        jax.Array: The steady state, or NaN.
    """
    from common.initial_conditions import STEADY_STATE_TOL, nonlinear_steady_state

    t0 = jnp.asarray(t0, dtype=jnp.float64)
    return nonlinear_steady_state(lambda y, p: rhs(t0, y, p), guess, params,
                                  tol=STEADY_STATE_TOL if tol is None else float(tol))


def make_simple_objective(loss_data: Mapping, mode: DataMode, time_grid: Sequence[float], weights=None, defaults=None,
                          prior_weight=0.0, *, networkmodel_layout: bool = False, return_breakdown: bool = False,
                          y0=None, sys=None, slices=None, pinn_config=None, pinn_spec=None, solver_config=None,
                          prior=None, adjoint: str | None = None, return_trajectory: bool = False, noise=None,
                          noise_prior: bool = True):
    """Create the scalar trajectory objective (``return_trajectory``: the objective returns (total, Y), the solved
    trajectory on ``time_grid``, for residual tables and sensitivities)

    The prior term comes only from ``prior`` (a networkmodel.priors.Prior, PRIOR-A); ``defaults`` and
    ``prior_weight`` are passed through to the quarantined PINN objective only. ``prior=None``, or a Prior with
    mode "none" (or strength 0), gives the data-only objective.

    The data term follows ``sys.observation_model``: "linear_fc_mse" (``multimodal_loss_from_trajectory``) or
    "log_fc_gaussian" (``log_fc_gaussian_nll``; its breakdown also holds the linear MSEs as mse_<m>). The noise
    treatment is ``sys.noise_sigma`` (``networkmodel.noise``): "estimated" takes σ_m from θ at ``noise.index`` (the
    parameterisation's raw coordinate) and, with ``noise_prior``, adds LK-2's prior −log N(ln σ_m; ln δ_m, sd) to the
    prior term (breakdown "noise_prior", included in "prior"); "fixed" uses σ_m = ``sys.noise_delta``. Under
    ``sys.ic_policy = "steady_state_all"`` each evaluation starts from the network steady state at θ, and the objective
    is NaN when none is accepted. An enabled ``pinn_config`` returns the experimental PINN objective instead.

    Args:
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.
        time_grid (Sequence[float]): Solver times.
        weights (Mapping | None): Modality weights λ_m.
        defaults: Passed to the PINN objective only.
        prior_weight (float): Passed to the PINN objective only.
        networkmodel_layout (bool): Use the network state layout and fold changes.
        return_breakdown (bool): The objective returns (total, breakdown).
        y0 (array-like | None): Initial state; None gives ones of the layout's dimension.
        sys: The System (observation model, noise settings, initial-condition policy); with ``slices`` it defines
            the RHS.
        slices (dict | None): {parameter group: slice of θ}.
        pinn_config: PINN configuration (experimental) or None.
        pinn_spec: PINN parameter layout.
        solver_config (DiffraxSolverConfig | None): Solver settings; None uses ``networkmodel_solver_config``.
        prior (networkmodel.priors.Prior | None): The prior.
        adjoint (str | None): Passed to ``solve_diffrax``.
        return_trajectory (bool): The objective returns (total, Y).
        noise (networkmodel.noise.NoiseModel | None): The σ_m layout ("estimated"; its modalities must be the
            likelihood's).
        noise_prior (bool): Add the σ_m prior (False: the data-only objective).

    Returns:
        Callable: ``objective(theta)`` returning the scalar total (or the tuple selected above).

    Raises:
        ValueError: When inputs are inconsistent or unsupported: invalid loss data, a ``y0`` of the wrong size, an
            unknown observation model or initial-condition policy, "steady_state_all" without the network RHS, or
            "log_fc_gaussian" with a prior in mode "penalty".
    """
    validate_loss_data(loss_data, mode)
    if pinn_config is not None and getattr(pinn_config, "enabled", False):
        from experimental.pinn.objective import make_pinn_objective

        return make_pinn_objective(
            loss_data=loss_data,
            mode=mode,
            time_grid=time_grid,
            weights=weights,
            defaults=defaults,
            prior_weight=prior_weight,
            networkmodel_layout=networkmodel_layout,
            return_breakdown=return_breakdown,
            y0=y0,
            sys=sys,
            slices=slices,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
        )
    t = jnp.asarray(time_grid, dtype=jnp.float64)
    prot_map = np.asarray(loss_data["prot_map"])
    if len(prot_map):
        layout = str(loss_data.get("state_layout", "standard"))
        offsets_np = prot_map[:, 0]
        counts_np = prot_map[:, 1]
        if layout == "combinatorial":
            # each protein block: 1 mRNA + 2^n_sites states
            state_width = 1 + counts_np  # counts_np already holds 2^n for combinatorial
        else:
            # standard: 1 mRNA + 1 unphospho protein + n_sites phospho states
            state_width = 2 + counts_np
        state_dim = int(np.max(offsets_np + state_width))
    else:
        state_dim = 2
    y0 = jnp.ones(state_dim, dtype=jnp.float64) if y0 is None else jnp.asarray(y0, dtype=jnp.float64)
    if y0.shape[0] != state_dim:
        raise ValueError(
            f"Initial state dimension {y0.shape[0]} does not match prot_map-derived dimension {state_dim}.")
    model_rhs = make_networkmodel_rhs(sys, slices) if sys is not None and slices is not None else None
    prior_active = prior is not None and prior.active
    # LK-1: the data term. "linear_fc_mse" (legacy): Σ_m λ_m MSE_m; "log_fc_gaussian": −log likelihood of ln FC.
    obs_model = str(getattr(sys, "observation_model", "linear_fc_mse"))
    if obs_model not in OBSERVATION_MODELS:
        raise ValueError(f"observation_model must be one of {OBSERVATION_MODELS}, got {obs_model!r}")
    lik_rows = None
    if obs_model == "log_fc_gaussian":
        lik_rows = likelihood_rows(loss_data, mode, weights)
        noise_sigma = str(getattr(sys, "noise_sigma", "estimated"))
        noise_delta = dict(getattr(sys, "noise_delta", {}) or {})
        if noise_sigma not in NOISE_SIGMA_MODES:
            raise ValueError(f"noise_sigma must be one of {NOISE_SIGMA_MODES}, got {noise_sigma!r} (the former "
                             "'profiled' closed form is replaced by 'estimated', networkmodel.noise)")
        if noise_sigma == "estimated" and (noise is None or tuple(noise.modalities) != tuple(
                m for m in ("protein", "mrna", "phospho") if m in lik_rows)):
            raise ValueError("noise_sigma 'estimated' needs the σ_m layout of θ (networkmodel.noise.NoiseModel) for "
                             f"the likelihood's modalities {sorted(lik_rows)}; build the objective through "
                             "networkmodel.problem")
        if prior_active and prior.mode == "penalty":
            raise ValueError("observation_model 'log_fc_gaussian' (nats) cannot be combined with a priors file in mode "
                             "'penalty' (objective units): use mode 'likelihood' (priors_likelihood.toml) or 'none'.")
    elif prior_active and prior.mode == "likelihood":
        raise ValueError("observation_model 'linear_fc_mse' (objective units) cannot be combined with a priors file in "
                         "mode 'likelihood' (nats): use observation_model 'log_fc_gaussian' with it, or a priors file in "
                         "mode 'penalty' (priors_lognormal.toml) or 'none' with linear_fc_mse (V13).")
    # N5: same config as export and diagnostics; a rebuild passes the run's own recorded config (N7 6a).
    solver_cfg = networkmodel_solver_config() if solver_config is None else solver_config

    # T1.2: the policy is the System's ("data": y0 is the constant data-built state; "steady_state_all": the rest
    # point under the pre-stimulus drive, a function of theta, with the data-built state as Newton's guess).
    ic_policy = str(getattr(sys, "ic_policy", "data"))
    ss_tol = getattr(sys, "steady_state_tol", None)
    if ic_policy not in ("data", "steady_state_all"):
        raise ValueError(f"initial_condition_policy must be 'data' or 'steady_state_all', got {ic_policy!r}")
    if ic_policy == "steady_state_all" and model_rhs is None:
        raise ValueError("initial_condition_policy 'steady_state_all' needs the network right-hand side")

    def objective(theta):
        """Scalar objective at raw ``theta`` (see ``make_simple_objective`` for the return forms)."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        ok = None
        if model_rhs is not None:
            physical_params = _unpack_theta_jax(theta, slices)
            rates = _flatten_params_for_slices_jax(physical_params, slices)
            start = y0
            if ic_policy == "steady_state_all":
                rest = network_steady_state(model_rhs, theta, y0, t0=t[0], tol=ss_tol)
                ok = jnp.all(jnp.isfinite(rest))
                start = jnp.where(ok, rest, y0)  # solvable start; the value is NaN below when there is no rest point
            Y = solve_diffrax(start, t, params=theta, rhs=model_rhs, config=solver_cfg, adjoint=adjoint)
        else:
            rates = jax.nn.softplus(theta)
            Y = solve_diffrax(y0, t, params=rates, config=solver_cfg, adjoint=adjoint)
        if Y.shape[1] != state_dim:
            raise ValueError(f"Solved trajectory state width {Y.shape[1]} does not match expected {state_dim}.")
        if lik_rows is None:
            total, breakdown = multimodal_loss_from_trajectory(
                Y, loss_data, mode, weights=weights, networkmodel_layout=networkmodel_layout
            )
        else:
            preds = predict_observables(Y, loss_data, mode, networkmodel_layout=networkmodel_layout)
            if noise_sigma == "estimated":  # σ_m from θ (networkmodel.noise), raw -> physical as every rate
                from networkmodel import parameterisation as _P

                sig = _P.to_physical_jax(theta[jnp.asarray(noise.index, dtype=jnp.int32)])
                sigma = {m: sig[k] for k, m in enumerate(noise.modalities)}
            else:
                sigma = noise_delta
            total, breakdown = log_fc_gaussian_nll(preds, lik_rows, noise_sigma=noise_sigma, noise_delta=sigma)
            for _m, (_pred, _obs, _w) in preds.items():  # the linear MSE at the same θ, for comparison only
                breakdown[f"mse_{_m}"] = _weighted_mse(_pred, _obs, _w)
        if prior_active:
            prior_term = prior_term_from_theta(prior, theta, slices, rates=rates)
            total = total + prior_term
            breakdown["prior"] = prior_term
        if lik_rows is not None and noise_sigma == "estimated" and noise_prior:  # LK-2's σ prior, in the prior term
            noise_term = noise.neg_log_prior(sig)
            total = total + noise_term
            breakdown["noise_prior"] = noise_term
            breakdown["prior"] = breakdown.get("prior", 0.0) + noise_term
        if ok is not None:  # no accepted steady state: a non-finite value, handled by the optimizer's stop path
            total = jnp.where(ok, total, jnp.nan)
        if return_trajectory:
            return jnp.asarray(total, dtype=jnp.float64), Y
        if return_breakdown:
            breakdown["scalar_total"] = jnp.asarray(total, dtype=jnp.float64)
            return jnp.asarray(total, dtype=jnp.float64), breakdown
        return jnp.asarray(total, dtype=jnp.float64)

    return objective


def warn_deprecated_backend_options(options: Mapping | object | None, logger_obj=None):
    """Warn about accepted-but-ignored backend options (and log what max_iter means: the iteration limit).

    Args:
        options (Mapping | object | None): Options as a mapping or an object with attributes (e.g. the parsed
            arguments); None does nothing.
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.
    """
    if options is None:
        return
    log = logger_obj or logger
    get = options.get if isinstance(options, Mapping) else lambda k, d=None: getattr(options, k, d)
    optimizer = get("optimizer", get("solver", None))
    if optimizer and str(optimizer).lower() in {"pymoo", "optuna", "nsga3", "unsga3", "spea2", "de", "ga", "scipy"}:
        msg = f"[Solver] Deprecated solver option '{optimizer}' mapped to jaxopt.ProjectedGradient."
        log.warning(msg)
        logging.getLogger().warning(msg)
    for key in ("max_iter", "n_gen"):  # n_gen: former name of max_iter
        it = get(key, None)
        if it is not None:
            msg = f"[Config] {key}={it!r} is the optimizer iteration limit (maxiter) of the networkmodel fit."
            log.info(msg)
            logging.getLogger().info(msg)
    for key in ("pop", "population_size", "use_custom_solver", "odeint", "solve_ivp"):
        val = get(key, None)
        if val is not None:
            msg = f"[Deprecated Config] {key}={val!r} is accepted but ignored by the JAXopt/Diffrax PhosKinTime path."
            log.warning(msg)
            logging.getLogger().warning(msg)
