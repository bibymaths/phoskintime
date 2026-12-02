"""Wrap the scalar JAX objective and optimizer used by the runner.

``GlobalODEScalarObjective`` builds the penalised scalar objective of the network model with
``networkmodel.backend.make_simple_objective`` (weighted per-modality data terms plus an optional prior term), and
solves it with ``networkmodel.optimizers.minimize_bounded`` (``solve``). It also gives diagnostics at a parameter
vector: the solved trajectory, per-row residuals and ODE solver statistics. ``build_weight_functions`` accepts only
uniform weighting (KNOWN_ISSUES N4); ``GlobalODE_MOO`` is a deprecated alias of the scalar objective. Importing the
module runs no optimization.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from networkmodel.backend import (
    DataMode,
    detect_data_mode,
    ensure_jax_float64,
    make_simple_objective,
    validate_loss_data,
)

from config.logconf import setup_logger
from networkmodel.config import RESULTS_DIR

logger = setup_logger(log_dir=RESULTS_DIR)


def _validate_slice_layout_covers_bounds(slices, bounds_size: int) -> int:
    """Validate that non-empty theta slices cover ``[0, bounds_size)`` exactly once.

    Empty slices are allowed (a parameter group without members).

    Args:
        slices (dict): {group name: slice} with explicit start and stop and step None or 1.
        bounds_size (int): Length of the mechanistic part of θ.

    Returns:
        int: ``bounds_size``.

    Raises:
        ValueError: If an entry is not such a slice, is out of range, overlaps another slice, or the slices leave
            a gap or an uncovered tail.
    """
    bounds_size = int(bounds_size)
    coverage = np.zeros(bounds_size, dtype=np.int8)

    for name, sl in slices.items():
        if not isinstance(sl, slice):
            raise ValueError(
                f"Slice layout entry {name!r} must be a slice, got {type(sl).__name__}."
            )

        if sl.step not in (None, 1):
            raise ValueError(
                f"Slice layout entry {name!r} must have step None or 1, got {sl.step!r}."
            )

        if sl.start is None or sl.stop is None:
            raise ValueError(
                f"Slice layout entry {name!r} must have explicit start and stop."
            )

        start = int(sl.start)
        stop = int(sl.stop)

        if start < 0 or stop < 0:
            raise ValueError(
                f"Slice layout entry {name!r} has negative bounds [{start}, {stop})."
            )

        if stop < start:
            raise ValueError(
                f"Slice layout entry {name!r} has invalid bounds [{start}, {stop})."
            )

        if stop > bounds_size:
            raise ValueError(
                f"Slice layout entry {name!r} [{start}, {stop}) exceeds bounds length {bounds_size}."
            )

        # Empty parameter groups are valid. They consume no theta entries.
        # Example: c_k: slice(n, n) when there are no kinases.
        if start == stop:
            continue

        if np.any(coverage[start:stop]):
            raise ValueError(
                f"Slice layout entry {name!r} overlaps another parameter slice."
            )

        coverage[start:stop] = 1

    missing = np.flatnonzero(coverage == 0)
    if missing.size:
        first = int(missing[0])

        if first == 0:
            raise ValueError(
                f"Slice layout does not cover bounds index {first}; non-empty slices must start at 0."
            )

        if np.all(missing == np.arange(first, bounds_size)):
            raise ValueError(
                f"Slice layout missing tail coverage starting at bounds index {first}."
            )

        raise ValueError(f"Slice layout has a gap at bounds index {first}.")

    return bounds_size


def build_weight_functions(method_protein="uniform", method_rna="uniform", time_grid=None):
    """Build placeholder weight functions for scalar optimization.

    Only uniform weighting is implemented (KNOWN_ISSUES.md N4); the function validates the methods and returns them.

    Args:
        method_protein (str): Weighting method for protein observations; must be "uniform".
        method_rna (str): Weighting method for RNA observations; must be "uniform".
        time_grid (array-like | None): Time grid, returned unchanged.

    Returns:
        dict: {"protein": method_protein, "rna": method_rna, "time_grid": time_grid}.

    Raises:
        ValueError: If a method is not "uniform".
    """
    for name, method in (("protein", method_protein), ("rna", method_rna)):
        if method != "uniform":
            raise ValueError(
                f"Weighting method {method!r} for {name} is not supported: only 'uniform' weighting is "
                "implemented (see KNOWN_ISSUES.md N4)."
            )
    return {"protein": method_protein, "rna": method_rna, "time_grid": time_grid}


class GlobalODEScalarObjective:
    """Evaluate and solve the scalar global ODE objective.

    Attributes:
        sys: The network system the objective simulates.
        slices (dict): {parameter group: slice of θ}.
        loss_data (dict): The observation arrays of the data terms.
        defaults: Default parameter values passed to the objective.
        prior: A ``networkmodel.priors.Prior`` or None (data-only objective).
        lambdas (dict): Modality weights ("protein", "rna", "phospho", default 1.0) and the prior weight ("prior",
            default 0.0).
        time_grid (np.ndarray): The solve's time grid (float64).
        xl (np.ndarray): Raw lower bounds of θ.
        xu (np.ndarray): Raw upper bounds of θ.
        n_var (int): Length of θ.
        n_obj (int): Number of objectives (always 1).
        fail_value (float): Value ``evaluate`` returns for a non-finite objective.
        data_mode (DataMode): Which modalities the objective fits.
        optimizer (str): Optimizer name (one of ``networkmodel.optimizers.OPTIMIZERS``).
        final_loss_breakdown (dict): Per-term objective values at the end of ``solve``.
        last_optimizer_result: The ``OptimizerResult`` of the last ``solve`` (None before).
    """

    def __init__(self, sys, slices, loss_data, defaults, lambdas, time_grid, xl, xu, fail_value=1e12,
                 data_mode: DataMode | None = None, pinn_config=None, pinn_spec=None, solver_config=None,
                 optimizer: str = "projected_gradient", prior=None, noise=None, noise_prior: bool = True, **_):
        """Initialize GlobalODEScalarObjective.

        Builds the objective (``make_simple_objective``) and a variant that also returns the per-term breakdown.
        The initial state is ``sys.data_y0()`` when the system has it, else ``sys.y0()``.

        Args:
            sys: The network system (structure, initial state, observation model, initial-condition policy).
            slices (dict | None): {parameter group: slice of θ}; must not contain "alpha" or "beta". When given, the
                non-empty slices must cover the mechanistic part of θ exactly (the bounds minus the prior's fitted
                hyperparameters on the tail, or ``pinn_spec.base_size`` in PINN mode).
            loss_data (dict): The observation arrays of the data terms.
            defaults: Default parameter values passed to the objective.
            lambdas (dict | None): Modality weights and the prior weight (see the class attributes).
            time_grid (array-like): The solve's time grid.
            xl (array-like): Raw lower bounds of θ (1-D).
            xu (array-like): Raw upper bounds of θ (1-D, same length).
            fail_value (float): Value ``evaluate`` returns for a non-finite objective.
            data_mode (DataMode | None): Fitted modalities; None detects them from ``loss_data``.
            pinn_config: PINN configuration (experimental) or None.
            pinn_spec: PINN parameter layout; required when ``pinn_config`` is enabled.
            solver_config: ODE solver configuration or None for the default.
            optimizer (str): Optimizer name (case-insensitive), one of ``networkmodel.optimizers.OPTIMIZERS``.
            prior: A ``networkmodel.priors.Prior`` or None (data-only).
            noise (networkmodel.noise.NoiseModel | None): The estimated σ_m on the tail of θ (log_fc_gaussian).
            noise_prior (bool): Add the σ_m prior (False: the data-only objective).
            **_: Further keyword arguments, ignored.

        Raises:
            ValueError: When inputs are inconsistent or unsupported: xl/xu shapes, alpha/beta in ``slices``, a slice
                layout that does not cover the bounds, a missing ``pinn_spec``, an unknown optimizer, or loss data
                that do not match the data mode.
        """
        ensure_jax_float64()
        self.sys = sys
        slices = slices or {}
        self.slices = slices
        self.loss_data = loss_data
        self.defaults = defaults
        self.prior = prior  # networkmodel.priors.Prior (PRIOR-A) or None (data-only)
        self.noise = noise  # networkmodel.noise.NoiseModel: estimated σ_m on the tail of θ (log_fc_gaussian)
        self.noise_prior = bool(noise_prior)
        self.lambdas = lambdas or {}
        self.time_grid = np.asarray(time_grid, dtype=np.float64)
        self.xl = np.asarray(xl, dtype=np.float64)
        self.xu = np.asarray(xu, dtype=np.float64)
        if self.xl.shape != self.xu.shape or self.xl.ndim != 1:
            raise ValueError(f"xl/xu must be same-length 1D vectors, got {self.xl.shape} and {self.xu.shape}")
        if slices:
            if "alpha" in slices or "beta" in slices:
                raise ValueError("alpha/beta are network construction weights and must not be optimized in theta.")
            # PRIOR-B: fitted prior hyperparameters (c_k partial pooling) and the estimated σ_m (networkmodel.noise)
            # sit on the tail of θ, outside the slices.
            mechanistic_size = self.xl.size - (int(getattr(prior, "n_hyper", 0)) if prior is not None else 0) - (
                int(getattr(noise, "n", 0)) if noise is not None else 0)
            if pinn_config is not None and getattr(pinn_config, "enabled", False):
                if pinn_spec is None:
                    raise ValueError("pinn_spec is required when PINN mode is enabled.")
                mechanistic_size = int(pinn_spec.base_size)

            theta_len = _validate_slice_layout_covers_bounds(slices, mechanistic_size)
        else:
            theta_len = self.xl.size
        self.n_var = len(self.xl)
        self.n_obj = 1
        self.fail_value = float(fail_value)
        self.data_mode = data_mode or detect_data_mode(loss_data=loss_data, logger_obj=logger)
        self.pinn_config = pinn_config
        self.pinn_spec = pinn_spec
        validate_loss_data(loss_data, self.data_mode)
        logger.info("[Objective] Single scalar objective initialized for mode %s", self.data_mode.data_mode)
        logger.info("[Objective] Parameter vector size: %d", self.n_var)
        # Global networkmodel scalar objective combines weighted modality MSEs on
        # fold-change observables (networkmodel_layout: the global state-to-observation mapping).
        objective_weights = {
            "protein": self.lambdas.get("protein", 1.0),
            "rna": self.lambdas.get("rna", 1.0),
            "phospho": self.lambdas.get("phospho", 1.0),
        }
        # The data-built state: the initial state under "data", Newton's guess under "steady_state_all" (T1.2).
        y0 = sys.data_y0() if hasattr(sys, "data_y0") else (sys.y0() if hasattr(sys, "y0") else None)
        self._y0 = y0
        self.solver_config = solver_config
        self._objective = make_simple_objective(
            loss_data,
            self.data_mode,
            self.time_grid,
            weights=objective_weights,
            defaults=self.defaults,
            prior_weight=float(self.lambdas.get("prior", 0.0)),
            prior=self.prior,
            networkmodel_layout=True,
            y0=y0,
            sys=sys,
            slices=slices,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
            solver_config=solver_config,
            noise=noise,
            noise_prior=noise_prior,
        )
        self._second_order_kwargs = dict(
            loss_data=loss_data, mode=self.data_mode, time_grid=self.time_grid, weights=objective_weights,
            defaults=self.defaults, prior_weight=float(self.lambdas.get("prior", 0.0)), prior=self.prior,
            networkmodel_layout=True, y0=y0, sys=sys, slices=slices, solver_config=solver_config, noise=noise,
            noise_prior=noise_prior)
        self._objective_raw = make_simple_objective(
            loss_data,
            self.data_mode,
            self.time_grid,
            weights=objective_weights,
            defaults=self.defaults,
            prior_weight=float(self.lambdas.get("prior", 0.0)),
            prior=self.prior,
            networkmodel_layout=True,
            return_breakdown=True,
            y0=y0,
            sys=sys,
            slices=slices,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
            solver_config=solver_config,
            noise=noise,
            noise_prior=noise_prior,
        )
        self.final_loss_breakdown = {}
        from networkmodel.optimizers import OPTIMIZERS

        self.optimizer = str(optimizer).strip().lower()
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")
        self.last_optimizer_result = None

    def solver_stats(self, x) -> dict:
        """ODE solver statistics (steps, accepted, rejected; DECISIONS_C1 item 6) of one solve at ``x`` with the
        objective's own RHS, initial state, time grid and solver configuration. Diagnostic only; no effect on the fit.

        Under the initial-condition policy "steady_state_all" the solve starts from the network steady state at ``x``,
        as the objective does.

        Args:
            x (array-like): Raw parameter vector.

        Returns:
            dict: The solver statistics with ``available`` True, or {"available": False, "reason": ...} when there is
            no system or initial state, or no accepted steady state.
        """
        import jax.numpy as jnp

        from networkmodel.backend import make_networkmodel_rhs, networkmodel_solver_config, solve_diffrax

        if self._y0 is None or not self.slices:
            return {"available": False, "reason": "no networkmodel system/initial state"}
        cfg = self.solver_config if self.solver_config is not None else networkmodel_solver_config()
        rhs = make_networkmodel_rhs(self.sys, self.slices)
        start = self._y0
        if getattr(self.sys, "ic_policy", "data") == "steady_state_all":  # T1.2: the solve the objective does
            from networkmodel.backend import network_steady_state

            rest = network_steady_state(rhs, jnp.asarray(x, dtype=jnp.float64), self._y0, t0=self.time_grid[0],
                                        tol=self.sys.steady_state_tol)
            if not bool(jnp.all(jnp.isfinite(rest))):
                return {"available": False, "reason": "no accepted steady state at these parameters"}
            start = rest
        _, stats = solve_diffrax(start, self.time_grid, params=jnp.asarray(x, dtype=jnp.float64), rhs=rhs,
                                 config=cfg, return_stats=True)
        stats["available"] = True
        return stats

    def trajectory_fn(self):
        """The objective variant that returns (objective, Y) (traceable; built once).

        Returns:
            Callable: θ → (objective value, trajectory Y), cached on the instance after the first call.
        """
        if getattr(self, "_objective_traj", None) is None:
            kwargs = dict(self._second_order_kwargs)
            self._objective_traj = make_simple_objective(kwargs.pop("loss_data"), kwargs.pop("mode"),
                                                         kwargs.pop("time_grid"), return_trajectory=True, **kwargs)
        return self._objective_traj

    def trajectory(self, x):
        """(objective, Y): the objective and the solved trajectory on the objective's time grid at raw ``x``.

        Args:
            x (array-like): Raw parameter vector.

        Returns:
            tuple[float, np.ndarray]: The objective value and the trajectory as a float64 array.
        """
        total, Y = self.trajectory_fn()(jnp.asarray(x, dtype=jnp.float64))
        return float(total), np.asarray(Y, dtype=np.float64)

    def residual_table(self, x):
        """Per-row residuals of the data term at raw ``x``: {modality: DataFrame(series, time_index, obs, pred,
        residual, in_likelihood)}. residual = ln obs − ln pred under observation_model "log_fc_gaussian", pred − obs
        under "linear_fc_mse"; in_likelihood: the row counts (weight > 0, not a baseline row with obs = 1).

        Under "log_fc_gaussian" the prediction is floored at ``baselines.FC_FLOOR`` before the logarithm. series is the
        protein index, or "protein|site" for phospho rows.

        Args:
            x (array-like): Raw parameter vector.

        Returns:
            dict[str, pd.DataFrame]: One table per fitted modality.
        """
        import pandas as pd

        from networkmodel.backend import OBS_KEYS, likelihood_rows, predict_observables
        from networkmodel.baselines import FC_FLOOR

        _, Y = self.trajectory(x)
        preds = predict_observables(jnp.asarray(Y), self.loss_data, self.data_mode, networkmodel_layout=True)
        rows = likelihood_rows(self.loss_data, self.data_mode, {"protein": self.lambdas.get("protein", 1.0),
                                                                "rna": self.lambdas.get("rna", 1.0),
                                                                "phospho": self.lambdas.get("phospho", 1.0)})
        log_model = str(getattr(self.sys, "observation_model", "linear_fc_mse")) == "log_fc_gaussian"
        out = {}
        for m, (pred, obs, _w) in preds.items():
            key = OBS_KEYS[m]
            pred, obs = np.asarray(pred, dtype=float), np.asarray(obs, dtype=float)
            p = np.asarray(self.loss_data[f"p_{key}"])
            series = [f"{int(a)}|{int(b)}" for a, b in zip(p, self.loss_data["s_pho"])] if m == "phospho" else \
                [str(int(a)) for a in p]
            keep = np.zeros(pred.size, bool)
            if m in rows:
                keep[rows[m]["index"]] = True
            with np.errstate(divide="ignore", invalid="ignore"):
                res = (np.log(obs) - np.log(np.maximum(pred, FC_FLOOR))) if log_model else (pred - obs)
            out[m] = pd.DataFrame({"series": series, "time_index": np.asarray(self.loss_data[f"t_{key}"], int),
                                   "obs": obs, "pred": pred, "residual": res, "in_likelihood": keep})
        return out

    def second_order_objective(self):
        """The same penalised objective, differentiable twice in forward mode (jacfwd of jacfwd): for the exact Hessian
        of the empirical-Bayes Laplace step.

        Returns:
            Callable: A new objective built with ``adjoint="forward"`` and the same data, weights, prior and system.
        """
        kwargs = dict(self._second_order_kwargs)
        return make_simple_objective(kwargs.pop("loss_data"), kwargs.pop("mode"), kwargs.pop("time_grid"),
                                     adjoint="forward", **kwargs)

    def objective(self, x):
        """Evaluate the scalar objective.

        Args:
            x (array-like): Raw parameter vector (converted to a float64 JAX array).

        Returns:
            jax.Array: The objective value (a scalar; may be non-finite).
        """
        return self._objective(jnp.asarray(x, dtype=jnp.float64))

    def evaluate(self, x) -> float:
        """Evaluate the scalar objective for compatibility callers.

        Args:
            x (array-like): Raw parameter vector.

        Returns:
            float: The objective value, or ``fail_value`` when it is not finite.
        """
        val = self.objective(x)
        return float(val) if np.isfinite(float(val)) else self.fail_value

    def _evaluate(self, x, out, *args, **kwargs):
        """Store ``[evaluate(x)]`` as a float64 array in ``out["F"]``."""
        out["F"] = np.asarray([self.evaluate(x)], dtype=np.float64)

    def solve(self, theta0, maxiter=50, tol=1e-6):
        """Run the scalar bounded optimization with self.optimizer (networkmodel.optimizers; default ProjectedGradient).

        In PINN "neuralode" mode the experimental Optax solver is used instead. Afterwards the per-group parameter
        movement is logged, ``final_loss_breakdown`` is set from the breakdown objective at the result, and
        ``last_optimizer_result`` holds the ``OptimizerResult`` (not in Optax mode).

        Args:
            theta0 (array-like): Raw start vector, same shape as the bounds.
            maxiter (int): Iteration limit.
            tol (float): Optimizer tolerance.

        Returns:
            tuple: (params, state, value): the optimized raw vector, the optimizer state and the final objective
            value.

        Raises:
            ValueError: If ``theta0`` and the bounds differ in shape.
        """
        theta0 = np.asarray(theta0, dtype=np.float64)

        logger.info("[GlobalObjective] theta0.shape=%s xl.shape=%s xu.shape=%s", theta0.shape, self.xl.shape,
                    self.xu.shape)

        if theta0.shape != self.xl.shape or theta0.shape != self.xu.shape:
            raise ValueError(f"theta0/xl/xu shape mismatch: {theta0.shape}, {self.xl.shape}, {self.xu.shape}")

        if (
            self.pinn_config is not None
            and getattr(self.pinn_config, "enabled", False)
            and str(getattr(self.pinn_config, "mode", "off")).lower() == "neuralode"
        ):
            from experimental.pinn.neuralsolver import solve_neuralode_optax

            logger.info("[GlobalObjective] Using Optax solver for pure NeuralODE mode.")

            params, state, value = solve_neuralode_optax(
                problem=self,
                theta0=theta0,
                xl=self.xl,
                xu=self.xu,
                pinn_spec=self.pinn_spec,
                maxiter=maxiter,
                learning_rate=float(getattr(self.pinn_config, "optax_learning_rate", 1e-3)),
                clip_norm=float(getattr(self.pinn_config, "optax_clip_norm", 1.0)),
                weight_decay=float(getattr(self.pinn_config, "optax_weight_decay", 1e-6)),
                optimizer=str(getattr(self.pinn_config, "optax_optimizer", "adamw")),
                logger=logger,
            )

            for name, sl in self.slices.items():
                delta = np.max(np.abs(params[sl] - theta0[sl])) if (sl.stop - sl.start) else 0.0
                logger.info("[Optimizer] Parameter group movement %s: max_abs_delta=%.8g", name, float(delta))

            if self.pinn_spec is not None and getattr(self.pinn_spec, "n_neural_params", 0):
                sl = self.pinn_spec.nn_slice
                delta = np.max(np.abs(params[sl] - theta0[sl])) if (sl.stop - sl.start) else 0.0
                logger.info("[Optimizer] Parameter group movement PINN_NN: max_abs_delta=%.8g", float(delta))

            raw_val, breakdown = self._objective_raw(jnp.asarray(params, dtype=jnp.float64))
            self.final_loss_breakdown = {k: float(v) for k, v in breakdown.items()}
            logger.info("[GlobalObjective] Final per-modality loss: %s", self.final_loss_breakdown)

            return params, state, value

        from networkmodel.optimizers import minimize_bounded

        res = minimize_bounded(self.objective, theta0, self.xl, self.xu, maxiter=maxiter, tol=tol,
                               optimizer=self.optimizer, logger_obj=logger)
        self.last_optimizer_result = res
        params, state, value = res.theta, res.state, res.final_objective
        for name, sl in self.slices.items():
            delta = np.max(np.abs(params[sl] - theta0[sl])) if (sl.stop - sl.start) else 0.0
            logger.info("[Optimizer] Parameter group movement %s: max_abs_delta=%.8g", name, float(delta))

        raw_val, breakdown = self._objective_raw(jnp.asarray(params, dtype=jnp.float64))

        self.final_loss_breakdown = {k: float(v) for k, v in breakdown.items()}

        logger.info("[GlobalObjective] Final per-modality loss: %s", self.final_loss_breakdown)

        if "phospho" not in self.final_loss_breakdown and self.data_mode.fit_phospho:
            logger.warning("[GlobalObjective] Phospho data were detected but no phospho loss was reported.")

        if np.isfinite(float(raw_val)) and abs(float(raw_val) - float(value)) > max(1e-6, 1e-6 * abs(float(value))):
            logger.warning("[GlobalObjective] Raw objective %.8g differs from optimizer value %.8g.",
                           float(raw_val), float(value))

        return params, state, value


class GlobalODE_MOO(GlobalODEScalarObjective):
    """Deprecated alias: builds the single scalar objective (the multi-objective problem was removed)."""

    def __init__(self, *args, **kwargs):
        """Log a deprecation warning and initialize ``GlobalODEScalarObjective``.

        Args:
            *args: Positional arguments forwarded to ``GlobalODEScalarObjective``.
            **kwargs: Keyword arguments forwarded to ``GlobalODEScalarObjective``.
        """
        logger.warning(
            "[Deprecated API] GlobalODE_MOO now constructs a single-objective JAXopt problem, not a legacy multi-layer vector-objective problem.")
        super().__init__(*args, **kwargs)
