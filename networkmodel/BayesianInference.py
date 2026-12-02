"""Inference utilities for PhosKinTime scalar JAXopt/Diffrax models.

The functions here operate on a caller-provided scalar JAX objective and numeric
parameter vectors. They are used by the networkmodel workflow and keep
pandas/matplotlib work outside differentiated functions.

Main entry points: ``InferenceContext`` (the objective, start, bounds and optimizer settings), ``run_multistart``
(multistart fit and start selection), ``run_profile_likelihood_standalone_processes`` (data-only profiles in
``networkmodel.ProfileWorker`` subprocesses, with checkpoints and reference refinement), ``run_profile_likelihood``
(in-process helper), ``run_numpyro_posterior`` and ``run_numpyro_posterior_standalone_processes`` (NumPyro NUTS
chains, the latter in ``networkmodel.PosteriorWorker`` subprocesses).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
import os
import sys
from pathlib import Path
import time
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import subprocess
from networkmodel.backend import (
    DataMode,
    ensure_jax_float64,
    project_alpha_blocks,
    project_beta_blocks,
    project_bounds,
)

from config.logconf import setup_logger
from networkmodel.config import RESULTS_DIR
from networkmodel.optimizers import minimize_bounded

logger = setup_logger(log_dir=RESULTS_DIR)


@dataclass(frozen=True)
class InferenceContext:
    """Everything a fit, profile or posterior run needs about one objective (immutable).

    Attributes:
        objective_fun (Callable): Scalar JAX objective of the raw parameter vector.
        theta0 (np.ndarray): Raw start vector (the fitted optimum for profiles and posteriors).
        lower (np.ndarray): Raw lower bounds.
        upper (np.ndarray): Raw upper bounds.
        mode (DataMode): The fitted modalities.
        output_dir (str | Path): Output folder.
        parameter_names (tuple[str, ...] | None): Parameter names in θ order.
        fixed_mask (np.ndarray | None): Coordinates held fixed.
        fixed_values (np.ndarray | None): Values of the fixed coordinates.
        alpha_block_ids (np.ndarray | None): Block ids for the α projection in the multistart parameter table.
        beta_block_ids (np.ndarray | None): Block ids for the β projection in the multistart parameter table.
        loss_kwargs (Mapping | None): Extra loss metadata copied to each worker.
        maxiter (int): Optimizer iteration limit.
        tol (float): Optimizer tolerance.
        optimizer (str): Optimizer name (``networkmodel.optimizers.OPTIMIZERS``).
        n_eff (int | None): Residuals in the active data terms (``utils.n_eff_from_loss_data``).
    """

    objective_fun: Callable
    theta0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    mode: DataMode
    output_dir: str | Path
    parameter_names: tuple[str, ...] | None = None
    fixed_mask: np.ndarray | None = None
    fixed_values: np.ndarray | None = None
    alpha_block_ids: np.ndarray | None = None
    beta_block_ids: np.ndarray | None = None
    loss_kwargs: Mapping | None = None
    maxiter: int = 50
    tol: float = 1e-6
    optimizer: str = "projected_gradient"  # networkmodel.optimizers.OPTIMIZERS ([networkmodel] optimizer)
    n_eff: int | None = None  # residuals in the active data terms (DECISIONS_C1 item 1; utils.n_eff_from_loss_data)

    def build_worker_kwargs(self, start_id: int, seed: int, theta_start: np.ndarray) -> dict:
        """Create an immutable per-worker copy of numeric residual/loss metadata.

        Args:
            start_id (int): The start's id.
            seed (int): The start's seed.
            theta_start (np.ndarray): The start vector.

        Returns:
            dict: start_id, seed, copies of theta_start, bounds and fixed mask/values, the data-mode metadata and
            the loss kwargs.
        """
        return {
            "start_id": int(start_id),
            "seed": int(seed),
            "theta_start": np.asarray(theta_start, dtype=np.float64).copy(),
            "lower": np.asarray(self.lower, dtype=np.float64).copy(),
            "upper": np.asarray(self.upper, dtype=np.float64).copy(),
            "fixed_mask": None if self.fixed_mask is None else np.asarray(self.fixed_mask, dtype=bool).copy(),
            "fixed_values": None if self.fixed_values is None else np.asarray(self.fixed_values,
                                                                              dtype=np.float64).copy(),
            "mode_metadata": {
                "data_mode": self.mode.data_mode,
                "available_layers": list(self.mode.available_layers),
                "active_loss_terms": list(self.mode.active_loss_terms),
                "skipped_loss_terms": list(self.mode.skipped_loss_terms),
            },
            "loss_kwargs": dict(self.loss_kwargs or {}),
        }


def configure_numpyro_parallel_chains(
        num_chains: int,
        *,
        cpu_threads_per_chain: int = 1,
        logger_obj=None,
) -> dict:
    """Configure JAX CPU devices for parallel NumPyro NUTS chains.

    Must run before JAX is imported for XLA device-count changes to fully apply.

    Sets the thread-count environment variables (when unset) to ``cpu_threads_per_chain`` and adds
    ``--xla_force_host_platform_device_count=<chains>`` and ``--xla_cpu_multi_thread_eigen=false`` to ``XLA_FLAGS``;
    logs a warning when JAX is already imported.

    Args:
        num_chains (int): Number of chains (at least 1).
        cpu_threads_per_chain (int): Threads per chain (at least 1).
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.

    Returns:
        dict: num_chains, cpu_threads_per_chain and the resulting xla_flags.
    """
    log = logger_obj or logger
    chains = max(1, int(num_chains))
    threads = max(1, int(cpu_threads_per_chain))

    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, str(threads))

    xla_flags = os.environ.get("XLA_FLAGS", "")

    needed = f"--xla_force_host_platform_device_count={chains}"
    if needed not in xla_flags:
        os.environ["XLA_FLAGS"] = f"{xla_flags} {needed}".strip()

    # Keep Eigen intra-op threading controlled. Parallelism should come from chains.
    if "--xla_cpu_multi_thread_eigen" not in os.environ["XLA_FLAGS"]:
        os.environ["XLA_FLAGS"] += " --xla_cpu_multi_thread_eigen=false"

    if "jax" in sys.modules:
        log.warning(
            "[Posterior] JAX was already imported before setting XLA_FLAGS. "
            "Parallel CPU device count may not change in this run. "
            "Set XLA_FLAGS before importing networkmodel for full parallel-chain speedup."
        )

    strategy = {
        "num_chains": chains,
        "cpu_threads_per_chain": threads,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }
    log.info("[Posterior] NumPyro parallel-chain strategy: %s", strategy)
    return strategy


def configure_jax_parallelism(max_workers: int | None = None, logger_obj=None) -> dict:
    """Set conservative thread env defaults before JAX work and report strategy.

    Thread-count variables default to 1, ``XLA_FLAGS`` defaults to single-threaded CPU, and JAX float64 is enabled.

    Args:
        max_workers (int | None): Requested workers (at least 1).
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.

    Returns:
        dict: requested_workers, effective_workers (the same), xla_flags and omp_num_threads.
    """
    workers = max(1, int(max_workers or 1))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    ensure_jax_float64()
    strategy = {
        "requested_workers": workers,
        "effective_workers": workers,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
    }
    (logger_obj or logger).info("[Inference] JAX/XLA multistart strategy: %s", strategy)
    return strategy


def generate_multistart_initials(theta0, lower, upper, n_starts: int, seed: int, fixed_mask=None, fixed_values=None,
                                 n_tail: int = 0) -> list[np.ndarray]:
    """Start 0: theta0 projected on the box; starts 1..n-1: log-uniform in physical space (softplus of the raw
    coordinate) within ``[softplus(lower), softplus(upper)]``, mapped back with the inverse softplus (DECISIONS_C1 3).

    ``n_tail``: prior hyperparameters on the tail of θ (c_k partial pooling). The model block is drawn from the seed's
    stream exactly as without a tail; the tail from its own stream (seed, 1), so pooling arms share the model starts.

    The physical transform is that of ``networkmodel.parameterisation`` (softplus, or exp under "log"). Every start is
    clipped into the box and has its fixed coordinates set (``backend.project_bounds``).

    Args:
        theta0 (array-like): Raw start 0.
        lower (array-like): Raw lower bounds.
        upper (array-like): Raw upper bounds.
        n_starts (int): Number of starts.
        seed (int): Random seed.
        fixed_mask (array-like | None): Fixed coordinates.
        fixed_values (array-like | None): Values of the fixed coordinates.
        n_tail (int): Number of hyperparameters on the tail of θ.

    Returns:
        list[np.ndarray]: The raw start vectors.
    """
    rng = np.random.default_rng(int(seed))
    n_tail = int(n_tail)
    if n_tail:
        n_model = np.asarray(theta0).size - n_tail
        rng_tail = np.random.default_rng([int(seed), 1])
    theta0 = np.asarray(theta0, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    starts = [np.asarray(project_bounds(theta0, lower, upper, fixed_mask, fixed_values), dtype=np.float64)]
    # DECISIONS_C1 item 3: log-uniform in physical space (softplus of the raw coordinate) within the bounds; the
    # former uniform-in-raw draws put almost all starts in the top decade of a wide rate box.
    from networkmodel import parameterisation as _P

    lo_p = _P.to_physical_np(np.minimum(lower, upper))  # softplus (default) or exp (T1.1 "log")
    hi_p = _P.to_physical_np(np.maximum(lower, upper))
    log_lo, log_hi = np.log(lo_p), np.log(hi_p)
    for _ in range(1, int(n_starts)):
        if n_tail:
            phys = np.exp(np.concatenate([rng.uniform(log_lo[:n_model], log_hi[:n_model]),
                                          rng_tail.uniform(log_lo[n_model:], log_hi[n_model:])]))
        else:
            phys = np.exp(rng.uniform(log_lo, log_hi))
        candidate = np.clip(_P.to_raw_np(phys), lower, upper)
        starts.append(np.asarray(project_bounds(candidate, lower, upper, fixed_mask, fixed_values), dtype=np.float64))
    return starts


def _param_names(n: int, names: Sequence[str] | None) -> list[str]:
    """``n`` parameter names: ``names`` truncated or padded with ``param_<i>`` (all ``param_<i>`` when None)."""
    if names is None:
        return [f"param_{i}" for i in range(n)]
    out = list(names)
    if len(out) < n:
        out.extend(f"param_{i}" for i in range(len(out), n))
    return out[:n]


def _posterior_profile_bounds(
        lower,
        upper,
        names: Sequence[str] | None,
        nonnegative_prefixes: tuple[str, ...] = ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"),
        eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the raw bounds with every interval where upper <= lower widened to upper = lower + ``eps``."""
    lower_eff = np.asarray(lower, dtype=np.float64).copy()
    upper_eff = np.asarray(upper, dtype=np.float64).copy()

    # Preserve raw theta-space bounds exactly except for invalid intervals. Physical
    # non-negativity constraints are already encoded by callers that construct theta
    # bounds and must not be imposed here because signed parameters can be profiled.
    _param_names(len(lower_eff), names)

    bad = upper_eff <= lower_eff
    if np.any(bad):
        upper_eff[bad] = lower_eff[bad] + eps

    return lower_eff, upper_eff


def _run_one_start(ctx: InferenceContext, start_id: int, seed: int, theta_start: np.ndarray) -> tuple[dict, np.ndarray]:
    """Fit one start with ``minimize_bounded``; returns (summary row, raw θ). A failure gives a row with success False
    and an all-NaN θ."""
    worker_kwargs = ctx.build_worker_kwargs(start_id, seed, theta_start)
    begin = time.perf_counter()
    try:
        res = minimize_bounded(
            ctx.objective_fun,
            worker_kwargs["theta_start"],
            worker_kwargs["lower"],
            worker_kwargs["upper"],
            maxiter=ctx.maxiter,
            tol=ctx.tol,
            fixed_mask=worker_kwargs["fixed_mask"],
            fixed_values=worker_kwargs["fixed_values"],
            optimizer=ctx.optimizer,
            logger_obj=logger,
        )
        params, value = res.theta, res.final_objective
        elapsed = time.perf_counter() - begin
        row = {
            "start_id": start_id,
            "seed": seed,
            "convergence_status": res.status,
            "success": True,
            "failure_reason": "",
            "final_objective": float(value),
            "active_loss_terms": ",".join(ctx.mode.active_loss_terms),
            "number_of_iterations": int(res.iterations),
            "solver_status": "diffrax",
            "optimizer_status": res.label,
            "stop_reason": res.stop_reason,
            "kkt_residual": float(res.kkt_residual),
            "restarts": int(getattr(res, "restarts", 0)),  # N26 2b: fresh restart from a near_converged stop
            "status_before_restart": str(getattr(res, "status_before_restart", "")),
            # A4: KinOpt/TFOpt acceptance record per start (optimizers.acceptance_record / scipy-slsqp)
            "optimizer_success": bool(res.success),
            "max_residual": float(res.max_residual),
            "kkt_stationarity": float(res.kkt_stationarity),
            "kkt_passed": bool(res.kkt_passed),
            "accepted": bool(res.accepted),
            "active_set_size": len(res.active_lower) + len(res.active_upper),
            "runtime_seconds": elapsed,
            "data_mode": ctx.mode.data_mode,
            "available_layers": ",".join(ctx.mode.available_layers),
        }
        return row, np.asarray(params, dtype=np.float64)
    except Exception as exc:
        elapsed = time.perf_counter() - begin
        logger.warning("[Inference] Start %s failed: %s", start_id, exc)
        row = {
            "start_id": start_id,
            "seed": seed,
            "convergence_status": "failed",
            "success": False,
            "failure_reason": str(exc),
            "final_objective": np.inf,
            "active_loss_terms": ",".join(ctx.mode.active_loss_terms),
            "number_of_iterations": 0,
            "solver_status": "failed",
            "optimizer_status": "failed",
            "optimizer_success": False,
            "accepted": False,
            "runtime_seconds": elapsed,
            "data_mode": ctx.mode.data_mode,
            "available_layers": ",".join(ctx.mode.available_layers),
        }
        return row, np.full_like(ctx.theta0, np.nan, dtype=np.float64)


MULTISTART_PARALLEL = ("threads", "processes", "sequential")


def select_best_start(summary: pd.DataFrame, optimizer: str) -> tuple[int, str]:
    """(start_id, rule) of the start that is kept.

    scipy-slsqp (KinOpt/TFOpt rule): the accepted start with the lowest objective (then the lowest start id); if no
    start is accepted, a warning and the lowest objective among the starts that ran. Other optimizers (unchanged):
    the lowest objective among the starts that ran.

    Args:
        summary (pd.DataFrame): The multistart summary (start_id, success, final_objective, accepted).
        optimizer (str): The optimizer name.

    Returns:
        tuple[int, str]: The kept start id and the rule that selected it.
    """
    ran = summary[summary["success"].astype(bool)]
    if str(optimizer) == "scipy-slsqp" and "accepted" in summary:
        acc = ran[ran["accepted"].fillna(False).astype(bool)]
        if len(acc):
            return int(acc.sort_values(["final_objective", "start_id"]).iloc[0]["start_id"]), "accepted, lowest objective"
        logger.warning("[Inference] No start passed the acceptance rule (success, bound residual <= 1e-10, KKT passed); "
                       "keeping the lowest objective.")
        return int(ran.sort_values("final_objective").iloc[0]["start_id"]), "no start accepted: lowest objective"
    return int(ran.sort_values("final_objective").iloc[0]["start_id"]), "lowest objective"


def run_multistart(ctx: InferenceContext, *, n_starts: int = 4, seed: int = 0, max_workers: int = 1,
                   parallel: str = "threads", payload: str | Path | None = None,
                   checkpoint: str | None = None) -> dict:
    """Run ``n_starts`` fits from the starts of generate_multistart_initials and keep one (select_best_start).

    ``parallel`` (multistart_parallel; used when max_workers > 1): "threads" (the former behaviour, one process),
    "processes" (spawned worker processes, each with XLA/OpenMP/BLAS limited to one thread; each worker rebuilds the
    objective from the run's payload, ``payload`` = posterior_run_config.json, so its results are those of the
    sequential path), or "sequential".

    Writes ``optimization/multistart_summary.csv``, ``multistart_parameters.csv`` and ``best_fit.csv`` under
    ``ctx.output_dir`` and plots under ``plots/multistart``. Start ``i`` uses seed ``seed + i``.

    With ``checkpoint`` (a run fingerprint, ``multistart_checkpoint.run_fingerprint``), every start that finishes
    successfully is saved at once under ``<output_dir>/multistart_checkpoints`` (P4), and starts already saved there
    under the same key are taken from the checkpoint instead of being solved again; the outputs and the selected start
    are those of an uninterrupted run. Without it nothing is checkpointed.

    Args:
        ctx (InferenceContext): The objective and settings.
        n_starts (int): Number of starts.
        seed (int): Base seed.
        max_workers (int): Parallel workers; 1 runs sequentially.
        parallel (str): "threads", "processes" or "sequential".
        payload (str | Path | None): The run's ``posterior_run_config.json`` (required for "processes").
        checkpoint (str | None): Run fingerprint for per-start checkpoints; None disables them.

    Returns:
        dict: summary, parameters, best (DataFrames), best_start_id, output_dir, selection_rule, parallel (the
        mode used) and resumed (sorted ids of the starts taken from checkpoints).

    Raises:
        ValueError: If ``parallel`` is unknown, or "processes" is used without ``payload``.
        RuntimeError: If every start failed.
    """
    out = Path(ctx.output_dir) / "optimization"
    plot_dir = Path(ctx.output_dir) / "plots" / "multistart"
    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    if parallel not in MULTISTART_PARALLEL:
        raise ValueError(f"multistart_parallel must be one of {MULTISTART_PARALLEL}, got {parallel!r}")
    strategy = configure_jax_parallelism(max_workers=max_workers, logger_obj=logger)
    n_tail = sum(1 for _n in (getattr(ctx, "parameter_names", None) or []) if "_hyper[" in str(_n))  # PRIOR-B pooling
    starts = generate_multistart_initials(ctx.theta0, ctx.lower, ctx.upper, n_starts, seed, ctx.fixed_mask,
                                          ctx.fixed_values, n_tail=n_tail)
    workers = strategy["effective_workers"]
    mode = "sequential" if workers <= 1 else parallel
    if mode == "processes" and payload is None:
        raise ValueError("multistart_parallel = 'processes' needs the run's payload (posterior_run_config.json)")
    # P4: finished starts are checkpointed as they finish; a rerun takes them from there.
    done: dict[int, tuple[dict, np.ndarray]] = {}
    keys: dict[int, str] = {}
    if checkpoint is not None:
        from networkmodel import multistart_checkpoint as ms_ckpt

        for i, theta in enumerate(starts):
            keys[i] = ms_ckpt.start_key(checkpoint, ctx, n_starts=n_starts, seed=seed, parallel=mode, start_id=i,
                                        theta_start=theta)
            saved = ms_ckpt.load(ctx.output_dir, keys[i], start_id=i, theta_start=theta)
            if saved is not None:
                done[i] = saved
    resumed = sorted(done)
    if resumed:
        logger.info("[Inference] %d of %d starts taken from checkpoints (%s).", len(resumed), len(starts),
                    Path(ctx.output_dir) / "multistart_checkpoints")

    def _finished(row: dict, params: np.ndarray) -> None:
        """Keep one finished start; checkpoint it at once when it succeeded."""
        sid = int(row["start_id"])
        done[sid] = (row, params)
        if checkpoint is not None and row.get("success"):
            ms_ckpt.save(ctx.output_dir, keys[sid], start_id=sid, seed=int(row["seed"]), theta_start=starts[sid],
                         row=row, theta=params)

    todo = [(i, seed + i, starts[i]) for i in range(len(starts)) if i not in done]
    if todo and mode == "processes":
        from networkmodel.multistart_workers import solve_starts_in_processes

        solve_starts_in_processes(payload, todo, n_workers=min(workers, len(todo)), on_result=_finished)
    elif todo and mode == "threads":
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one_start, ctx, i, s, theta) for i, s, theta in todo]
            for fut in as_completed(futs):
                _finished(*fut.result())
    else:
        for i, s, theta in todo:
            _finished(*_run_one_start(ctx, i, s, theta))
    rows = [done[i][0] for i in sorted(done)]
    param_map = {sid: params for sid, (_row, params) in done.items()}
    names = _param_names(len(ctx.theta0), ctx.parameter_names)
    summary = pd.DataFrame(rows)
    success = summary[summary["success"]]
    if success.empty:
        summary.to_csv(out / "multistart_summary.csv", index=False)
        raise RuntimeError("All multistart optimization runs failed see optimization/multistart_summary.csv.")
    best_start, selection_rule = select_best_start(summary, ctx.optimizer)
    summary["selected_best"] = summary["start_id"] == best_start
    param_rows = []
    for row in rows:
        values = param_map[int(row["start_id"])]
        record = {"start_id": row["start_id"], "seed": row["seed"], "success": row["success"],
                  "selected_best": row["start_id"] == best_start}
        record.update({name: values[i] for i, name in enumerate(names)})
        if ctx.alpha_block_ids is not None:
            alpha = np.asarray(project_alpha_blocks(values[: len(ctx.alpha_block_ids)], ctx.alpha_block_ids),
                               dtype=float)
            record.update({f"alpha_{i}": v for i, v in enumerate(alpha)})
        if ctx.beta_block_ids is not None:
            beta = np.asarray(project_beta_blocks(values[: len(ctx.beta_block_ids)], ctx.beta_block_ids), dtype=float)
            record.update({f"beta_{i}": v for i, v in enumerate(beta)})
        param_rows.append(record)
    param_df = pd.DataFrame(param_rows)
    best_df = param_df[param_df["selected_best"]].copy()
    summary.to_csv(out / "multistart_summary.csv", index=False)
    param_df.to_csv(out / "multistart_parameters.csv", index=False)
    best_df.to_csv(out / "best_fit.csv", index=False)
    _plot_multistart(summary, param_df, names, plot_dir)
    return {"summary": summary, "parameters": param_df, "best": best_df, "best_start_id": best_start, "output_dir": out,
            "selection_rule": selection_rule, "parallel": mode, "resumed": resumed}


def _plot_multistart(summary: pd.DataFrame, params: pd.DataFrame, names: Sequence[str], plot_dir: Path) -> None:
    """Objective histogram, ranked objectives and the first parameter against the objective (PNG files)."""
    finite = summary[np.isfinite(summary["final_objective"])]
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.hist(finite["final_objective"], bins=max(1, min(10, len(finite))))
    ax.set_xlabel("final scalar objective")
    ax.set_ylabel("start count")
    fig.tight_layout()
    fig.savefig(plot_dir / "objective_distribution.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(np.arange(len(finite)), np.sort(finite["final_objective"].to_numpy()), marker="o")
    ax.set_xlabel("rank")
    ax.set_ylabel("final scalar objective")
    fig.tight_layout()
    fig.savefig(plot_dir / "ranked_objective.png", dpi=300)
    plt.close(fig)
    if names:
        first = names[0]
        fig, ax = plt.subplots(figsize=(4, 3))
        good = params[params["success"]]
        ax.scatter(good[first], finite.sort_values("start_id")["final_objective"].to_numpy()[: len(good)])
        ax.set_xlabel(first)
        ax.set_ylabel("final scalar objective")
        fig.tight_layout()
        fig.savefig(plot_dir / "parameter_objective_tradeoff.png", dpi=300)
        plt.close(fig)


def run_profile_likelihood_standalone_processes(
        *,
        run_config_path: str | Path,
        output_dir: str | Path,
        parameter_indices: Sequence[int],
        grid_size: int = 5,
        max_workers: int = 1,
        timeout_seconds: int | None = None,
) -> dict:
    """Run profile likelihood in standalone subprocesses.

    Each subprocess profiles one parameter over the requested grid and then exits,
    releasing JAX/XLA/LLVM memory back to the OS.

    A reference worker (``ProfileWorker --reference``) runs first and writes ``profiles/profile_reference.json``; then
    at most ``max_workers`` parameter workers run at once. Finished workers are checkpointed
    (``networkmodel.profile_checkpoint``) and taken from the checkpoint on a restart. When a profile point beats the
    reference by more than ``utils.REFERENCE_BEAT_TOL``, the reference is refitted from the best such point and every
    profile is recomputed, for at most ``utils.REFINE_MAX_ROUNDS`` rounds (DECISIONS_C1_REFINE A); the parameters that
    still beat it are recorded as unstable in ``profile_reference_refinement.json``.

    Args:
        run_config_path (str | Path): The payload's ``posterior_run_config.json``.
        output_dir (str | Path): The run's output folder.
        parameter_indices (Sequence[int]): Indices of the profiled parameters.
        grid_size (int): Grid size passed to each worker.
        max_workers (int): Parallel parameter workers.
        timeout_seconds (int | None): Timeout of the reference worker; None or 0 reads
            ``PROFILE_WORKER_TIMEOUT_SECONDS`` (0 = none).

    Returns:
        dict: summary (all profile points), worker_status, output_dir, reference and refinement.

    Raises:
        RuntimeError: If the reference worker fails or every parameter worker fails.
    """
    run_config_path = Path(run_config_path)
    output_dir = Path(output_dir)

    worker_root = output_dir / "profile_workers"
    out = output_dir / "profiles"
    plot_dir = output_dir / "plots" / "profile_likelihood"

    worker_root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    indices = [int(i) for i in parameter_indices]
    n_workers = max(1, int(max_workers))
    timeout_seconds = timeout_seconds or int(os.environ.get("PROFILE_WORKER_TIMEOUT_SECONDS", "0") or 0)

    logger.info(
        "[Profile] Launching standalone profile workers for %d parameters with max_workers=%d.",
        len(indices),
        n_workers,
    )

    def _start_worker(param_idx: int, starts_file: Path | None = None):
        """Launch a ProfileWorker subprocess (``param_idx < 0``: the reference); returns (index, process, log
        handle, log path)."""
        worker_dir = worker_root / (f"param_{param_idx:04d}" if param_idx >= 0 else "reference")
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_log = worker_dir / "worker_stdout_stderr.log"
        if param_idx >= 0:  # a worker that dies early must not leave an earlier run's status behind
            (worker_dir / "profile_status.json").unlink(missing_ok=True)

        cmd = [
            sys.executable,
            "-m",
            "networkmodel.ProfileWorker",
            "--run-config",
            str(run_config_path),
        ]
        if param_idx >= 0:
            cmd += ["--parameter-index", str(param_idx), "--grid-size", str(int(grid_size))]
        else:  # DECISIONS_C1 item 1: data-only reference optimum and threshold, before any parameter
            cmd += ["--reference"]
            if starts_file is not None:  # DECISIONS_C1_REFINE A: refinement round, refit from these starts
                cmd += ["--starts-file", str(starts_file)]

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

        fh = open(worker_log, "w")

        logger.info("[Profile] Starting parameter %d: %s", param_idx, " ".join(cmd))

        proc = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
            env=env,
        )

        return param_idx, proc, fh, worker_log

    # DECISIONS_C1 item 1: the data-only reference is computed before the parameter workers.
    ref_path = out / "profile_reference.json"

    # DECISIONS_S4 item 2: finished workers are checkpointed; a restarted run does not launch them again.
    from networkmodel import profile_checkpoint as checkpoint

    run_hash = checkpoint.run_fingerprint(run_config_path, output_dir)

    def _reference(starts_file: Path | None = None) -> dict:
        """The data-only reference: from its checkpoint, or by running the reference worker (and checkpointing it)."""
        key = checkpoint.worker_key(run_hash, "reference",
                                    b"" if starts_file is None else Path(starts_file).read_bytes())
        saved = checkpoint.load(output_dir, key)
        if saved is not None:
            logger.info("[Profile] Reference taken from checkpoint %s.", key)
            ref_path.write_text(saved["reference_json"], encoding="utf-8")
            return json.loads(saved["reference_json"])
        _, ref_proc, ref_fh, ref_log = _start_worker(-1, starts_file)
        ref_rc = ref_proc.wait(timeout=timeout_seconds or None) if hasattr(ref_proc, "wait") else None
        while ref_rc is None:
            ref_rc = ref_proc.poll()
            if ref_rc is None:
                time.sleep(2.0)
        ref_fh.close()
        if int(ref_rc) != 0 or not ref_path.exists():
            raise RuntimeError(f"Profile reference worker failed (return code {ref_rc}); see {ref_log}.")
        text = ref_path.read_text(encoding="utf-8")
        ref = json.loads(text)
        if _unchanged() and not any(s.get("status") == "failed" for s in ref.get("starts", [])):
            checkpoint.save(output_dir, key, {"reference_json": text})
        return ref

    def _unchanged() -> bool:
        """Inputs and source as at the start: otherwise a result is not stored under that fingerprint."""
        return checkpoint.run_fingerprint(run_config_path, output_dir) == run_hash

    def _parameter_key(param_idx: int, reference: dict) -> str:
        """Checkpoint key of one parameter worker (grid size and reference centre included)."""
        centre = json.dumps({k: reference.get(k) for k in ("f_ref", "theta_ref", "theta_hat")}, sort_keys=True)
        return checkpoint.worker_key(run_hash, f"param_{param_idx:04d}", str(int(grid_size)).encode(),
                                     centre.encode())

    def _restore(param_idx: int, saved: dict) -> dict:
        """Write the checkpointed worker files back and return the worker's status record."""
        worker_dir = worker_root / f"param_{param_idx:04d}"
        worker_dir.mkdir(parents=True, exist_ok=True)
        status = saved["status"]
        Path(status["result_csv"]).write_text(saved["result_csv_text"], encoding="utf-8")
        (worker_dir / "profile_status.json").write_text(json.dumps(
            {k: v for k, v in status.items() if k not in ("return_code", "worker_log")}, indent=2), encoding="utf-8")
        return status

    def _profiles(reference: dict):
        """Run or restore every parameter worker; returns (summary, status table, per-parameter frames, statuses)."""
        pending = list(indices)
        running: list[tuple[int, subprocess.Popen, object, Path]] = []
        statuses = []
        # Keep only max_workers active at once.
        while pending or running:
            while pending and len(running) < n_workers:
                idx = pending.pop(0)
                saved = checkpoint.load(output_dir, _parameter_key(idx, reference))
                if saved is None:
                    running.append(_start_worker(idx))
                else:
                    logger.info("[Profile] Parameter %d taken from checkpoint.", idx)
                    statuses.append(_restore(idx, saved))

            still_running = []

            for param_idx, proc, fh, worker_log in running:
                return_code = proc.poll()

                if return_code is None:
                    still_running.append((param_idx, proc, fh, worker_log))
                    continue

                fh.close()

                status_path = worker_root / f"param_{param_idx:04d}" / "profile_status.json"

                if status_path.exists():
                    with open(status_path) as f:
                        status = json.load(f)
                else:
                    status = {
                        "parameter_index": param_idx,
                        "success": False,
                        "state": "missing_status",
                        "failure_reason": "profile_status.json was not written",
                        "result_csv": "",
                    }

                status["return_code"] = int(return_code)
                status["worker_log"] = str(worker_log)
                statuses.append(status)
                csv = status.get("result_csv", "")
                if return_code == 0 and status.get("success") and csv and Path(csv).exists() and _unchanged():
                    points = pd.read_csv(csv)
                    # failed grid points (e.g. out of memory) are not kept: a restart computes the parameter again
                    if "success" not in points or points["success"].astype(bool).all():
                        checkpoint.save(output_dir, _parameter_key(param_idx, reference),
                                        {"status": status,
                                         "result_csv_text": Path(csv).read_text(encoding="utf-8")})

            running = still_running

            if running:
                time.sleep(2.0)

        order = {idx: i for i, idx in enumerate(indices)}  # independent of which worker finished first
        statuses.sort(key=lambda s: order.get(int(s.get("parameter_index", -1)), len(order)))
        status_df = pd.DataFrame(statuses)
        status_df.to_csv(out / "profile_worker_status.csv", index=False)

        result_dfs = []

        for status in statuses:
            if not bool(status.get("success", False)):
                continue

            result_csv = status.get("result_csv", "")
            if not result_csv or not Path(result_csv).exists():
                continue

            df = pd.read_csv(result_csv)
            result_dfs.append(df)

            # Copy per-parameter CSV into canonical profiles directory.
            target = out / Path(result_csv).name
            df.to_csv(target, index=False)

            try:
                _plot_profile(
                    df,
                    plot_dir / Path(result_csv).name.replace(".csv", ".png"),
                )
            except Exception as exc:
                logger.warning(
                    "[Profile] Could not plot profile %s: %s",
                    result_csv,
                    exc,
                )

        if not result_dfs:
            raise RuntimeError(
                "All standalone profile workers failed. "
                "See profiles/profile_worker_status.csv and profile_workers/*/worker_stdout_stderr.log."
            )

        summary = pd.concat(result_dfs, ignore_index=True)
        # DECISIONS_C1 item 1: deltas relative to the data-only reference, not the grid minimum.
        summary["delta_objective"] = summary["objective_value"] - float(reference["f_ref"])

        return summary, status_df, result_dfs, statuses

    # DECISIONS_C1_REFINE A: iterative reference refinement. A profile point that beats the reference by more than
    # REFERENCE_BEAT_TOL (N26 noise) means the reference is not the data-only minimum: refit the reference from the
    # best such point (and the previous reference) and recompute every profile; at most REFINE_MAX_ROUNDS rounds.
    # Parameters whose profiles still beat the reference afterwards are reported as unstable.
    from networkmodel.utils import REFERENCE_BEAT_TOL, REFINE_MAX_ROUNDS, points_beating_reference

    reference = _reference()
    history = []
    rounds = 0
    while True:
        summary, status_df, result_dfs, statuses = _profiles(reference)
        beat = points_beating_reference(summary, float(reference.get("f_ref", float("nan"))))
        history.append({"round": rounds, "f_ref": reference.get("f_ref"), "reference_status": reference.get("status"),
                        "reference_start": reference.get("reference_start"), "n_beating": int(len(beat)),
                        "best_beating_objective": float(beat["objective_value"].iloc[0]) if len(beat) else None,
                        "beating_parameters": sorted(set(beat["parameter_name"])) if len(beat) else []})
        summary.to_csv(out / f"profile_likelihood_summary_round{rounds}.csv", index=False)
        if beat.empty or rounds >= REFINE_MAX_ROUNDS:
            break
        rounds += 1
        best = np.asarray(json.loads(beat["optimized_free_parameters"].iloc[0]), dtype=np.float64)
        starts = [best]
        if "theta_ref" in reference and np.asarray(reference["theta_ref"]).shape == best.shape:
            starts.append(np.asarray(reference["theta_ref"], dtype=np.float64))
        starts_file = out / f"profile_reference_refine_round{rounds}.npy"
        np.save(starts_file, np.vstack(starts))
        logger.info("[Profile] Refinement round %d: %d points beat f_ref %.10g by > %g (best %.10g, %s); refitting "
                    "the reference.", rounds, len(beat), reference.get("f_ref"), REFERENCE_BEAT_TOL,
                    beat["objective_value"].iloc[0], beat["parameter_name"].iloc[0])
        reference = _reference(starts_file)
    unstable = history[-1]["beating_parameters"]
    refinement = {"rounds": rounds, "max_rounds": REFINE_MAX_ROUNDS, "tolerance": REFERENCE_BEAT_TOL,
                  "unstable_parameters": unstable, "history": history}
    with open(out / "profile_reference_refinement.json", "w") as f:
        json.dump(refinement, f, indent=2)

    summary.to_csv(out / "profile_likelihood_summary.csv", index=False)

    failed = status_df[(status_df["success"] != True) | (status_df["return_code"] != 0)]
    if len(failed) > 0:
        logger.warning(
            "[Profile] %d/%d standalone profile workers failed. "
            "See profiles/profile_worker_status.csv.",
            len(failed),
            len(status_df),
        )

    logger.info(
        "[Profile] Standalone profile likelihood complete. Successful profiles: %d/%d.",
        len(result_dfs),
        len(indices),
    )

    return {
        "summary": summary,
        "worker_status": status_df,
        "output_dir": out,
        "reference": reference,
        "refinement": refinement,
    }


def run_profile_likelihood(ctx: InferenceContext, *, parameter_indices: Sequence[int], grid_size: int = 5) -> dict:
    """In-process profile of ``ctx.objective_fun`` on a linear raw grid between the bounds of each parameter.

    Profiles the objective as given, centred on ``ctx.theta0`` (no data-only reference refit, no labels); the runner
    uses ``run_profile_likelihood_standalone_processes`` instead. delta_objective is relative to the lowest finite
    objective of each parameter's profile. Writes ``profiles/profile_likelihood_<name>.csv``, the summary CSV and
    plots under ``ctx.output_dir``.

    Args:
        ctx (InferenceContext): The objective and settings.
        parameter_indices (Sequence[int]): Indices of the profiled parameters.
        grid_size (int): Grid points per parameter.

    Returns:
        dict: summary (DataFrame of all points) and output_dir.
    """
    out = Path(ctx.output_dir) / "profiles"
    plot_dir = Path(ctx.output_dir) / "plots" / "profile_likelihood"
    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    names = _param_names(len(ctx.theta0), ctx.parameter_names)
    lower_eff = np.asarray(ctx.lower, dtype=np.float64).copy()
    upper_eff = np.asarray(ctx.upper, dtype=np.float64).copy()

    bad = upper_eff <= lower_eff
    if np.any(bad):
        upper_eff[bad] = lower_eff[bad] + 1e-12

    all_rows = []
    for idx in parameter_indices:
        logger.info(f"Processing parameter {idx} of {len(parameter_indices)}")
        idx = int(idx)
        values = np.linspace(lower_eff[idx], upper_eff[idx], int(grid_size))
        rows = []
        for gv in values:
            logger.info(f"Processing value {gv} of {len(values)} for parameter {idx}")
            fixed_mask = np.zeros_like(ctx.theta0, dtype=bool) if ctx.fixed_mask is None else np.asarray(ctx.fixed_mask,
                                                                                                         dtype=bool).copy()
            fixed_values = np.asarray(ctx.theta0, dtype=np.float64).copy() if ctx.fixed_values is None else np.asarray(
                ctx.fixed_values, dtype=np.float64).copy()
            fixed_mask[idx] = True
            fixed_values[idx] = gv
            try:
                res = minimize_bounded(
                    ctx.objective_fun,
                    fixed_values,
                    lower_eff,
                    upper_eff,
                    maxiter=ctx.maxiter,
                    tol=ctx.tol,
                    fixed_mask=fixed_mask,
                    fixed_values=fixed_values,
                    optimizer=ctx.optimizer,
                    logger_obj=logger,
                )
                params, value = res.theta, res.final_objective
                row = {"parameter_name": names[idx], "parameter_index": idx, "grid_value": gv, "objective_value": value,
                       "iterations": int(res.iterations), "success": True, "optimizer_status": res.label,
                       "convergence_status": res.status, "stop_reason": res.stop_reason, "failure_reason": "",
                       "optimized_free_parameters": json.dumps(params.tolist()), "data_mode": ctx.mode.data_mode,
                       "active_loss_terms": ",".join(ctx.mode.active_loss_terms)}
            except Exception as exc:
                row = {"parameter_name": names[idx], "parameter_index": idx, "grid_value": gv,
                       "objective_value": np.inf, "success": False, "optimizer_status": "failed",
                       "failure_reason": str(exc), "optimized_free_parameters": "[]", "data_mode": ctx.mode.data_mode,
                       "active_loss_terms": ",".join(ctx.mode.active_loss_terms)}
            rows.append(row)
            all_rows.append(row)
        df = pd.DataFrame(rows)
        finite_min = df.loc[np.isfinite(df["objective_value"]), "objective_value"].min()
        df["delta_objective"] = df["objective_value"] - finite_min
        # In-process helper: profiles ctx.objective_fun as given, centred on ctx.theta0 (no data-only reference
        # refit, no labels). The runner uses the standalone workers (DECISIONS_C1 items 1-2).
        df = annotate_profile(df, theta_ref_raw=float(np.asarray(ctx.theta0)[idx]),
                              f_ref=objective_at(ctx.objective_fun, ctx.theta0),
                              theta_hat_raw=float(np.asarray(ctx.theta0)[idx]), maxiter=ctx.maxiter)
        df.to_csv(out / f"profile_likelihood_{names[idx]}.csv", index=False)
        _plot_profile(df, plot_dir / f"profile_likelihood_{names[idx]}.png")
    summary = pd.DataFrame(all_rows)
    if not summary.empty:
        mins = summary[np.isfinite(summary["objective_value"])].groupby("parameter_name")["objective_value"].transform(
            "min")
        summary.loc[np.isfinite(summary["objective_value"]), "delta_objective"] = summary.loc[np.isfinite(
            summary["objective_value"]), "objective_value"] - mins
    summary.to_csv(out / "profile_likelihood_summary.csv", index=False)
    return {"summary": summary, "output_dir": out}


PROFILE_SCALE_NOTE = ("data-only weighted-MSE objective (prior off); delta_objective is relative to the data-only "
                      "reference f_ref (refit from theta-hat with the prior off) and is NOT -2 log L; labels use "
                      "the threshold chi2(1, 0.95) x f_ref / n_eff: approximate; no proper likelihood yet (N6) "
                      "(KNOWN_ISSUES N13)")


def annotate_profile(df: pd.DataFrame, *, theta_ref_raw: float, f_ref: float, theta_hat_raw: float,
                     maxiter: int) -> pd.DataFrame:
    """N13 option A / DECISIONS_C1 item 1: label the profile scale, report the data-only reference (centre and
    objective), the fitted (penalized) optimum, and per-point convergence (the optimizer's status "converged").

    Without a convergence_status column, a point counts as converged when it succeeded within ``maxiter`` iterations.

    Args:
        df (pd.DataFrame): Profile points (objective_value, success, convergence_status or iterations).
        theta_ref_raw (float): Raw reference value of the profiled parameter.
        f_ref (float): Reference objective.
        theta_hat_raw (float): Raw fitted value of the profiled parameter.
        maxiter (int): The optimizer's iteration limit.

    Returns:
        pd.DataFrame: A copy with objective_scale, theta_ref_raw, f_ref, theta_hat_raw, delta_vs_reference and
        converged columns.
    """
    df = df.copy()
    df["objective_scale"] = PROFILE_SCALE_NOTE
    df["theta_ref_raw"] = float(theta_ref_raw)
    df["f_ref"] = float(f_ref)
    df["theta_hat_raw"] = float(theta_hat_raw)
    df["delta_vs_reference"] = df["objective_value"] - float(f_ref)
    if "convergence_status" in df:  # the optimizer's own stop criterion (networkmodel.optimizers)
        df["converged"] = df["success"].astype(bool) & (df["convergence_status"] == "converged")
    elif "iterations" in df:
        df["converged"] = df["success"].astype(bool) & (df["iterations"] < int(maxiter))
    return df


def objective_at(objective_fun, theta) -> float:
    """Objective at the fitted optimum (eager evaluation), for the profile reference.

    Args:
        objective_fun (Callable): Scalar JAX objective.
        theta (array-like): Raw parameter vector.

    Returns:
        float: The objective value, or NaN (logged) when the evaluation raises.
    """
    import jax.numpy as jnp

    try:
        return float(objective_fun(jnp.asarray(theta, dtype=jnp.float64)))
    except Exception:  # reported, not hidden: the column then reads NaN
        logger.exception("[Profile] Objective at the fitted optimum could not be evaluated.")
        return float("nan")


def _plot_profile(df: pd.DataFrame, path: Path) -> None:
    """Plot one profile to ``path``: physical log axis for data-only profiles, raw axis otherwise."""
    fig, ax = plt.subplots(figsize=(4, 3))
    if "grid_value_physical" in df:  # data-only profile (DECISIONS_C1): physical, log axis
        d = df.sort_values("grid_value_physical")
        ax.plot(d["grid_value_physical"], d["objective_value"], marker="o", label="objective")
        if "converged" in d:
            nc = d[~d["converged"].astype(bool)]
            ax.plot(nc["grid_value_physical"], nc["objective_value"], "x", color="red", label="not converged")
        ax.set_xscale("log")
        ax.set_xlabel("profiled parameter (physical, log scale)")
        if "theta_ref_raw" in d:
            from networkmodel import parameterisation as _P

            ax.axvline(float(_P.to_physical_np(d["theta_ref_raw"].iloc[0])), color="grey", linestyle=":",
                       label="data-only reference")
        ax.set_ylabel("data-only objective (weighted MSE)")
        ax.set_title("approximate; no proper likelihood yet (N6)", fontsize=7)
    else:
        ax.plot(df["grid_value"], df["objective_value"], marker="o", label="objective")
        ax.set_xlabel("profiled parameter (raw softplus coordinate)")
        ax.set_ylabel("training objective (weighted MSE)")
    if "theta_hat_raw" in df and "grid_value_physical" not in df:
        ax.axvline(float(df["theta_hat_raw"].iloc[0]), color="grey", linestyle=":", label="fitted optimum")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _np_softplus(x: np.ndarray) -> np.ndarray:
    """Stable NumPy softplus: log(1 + exp(x))."""
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _np_softplus_inv(y: np.ndarray) -> np.ndarray:
    """Stable inverse softplus for y > 0: log(exp(y) - 1) = y + log(1 - exp(-y))."""
    y = np.asarray(y, dtype=np.float64)
    return y + np.log(-np.expm1(-y))


def _theta_to_unit_interval(theta, lower, upper, *, eps: float = 1e-6) -> np.ndarray:
    """Map raw theta into unit interval for NumPyro initialization."""
    theta = np.asarray(theta, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    width = upper - lower

    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        bad = np.where(~np.isfinite(lower) | ~np.isfinite(upper))[0].tolist()
        raise ValueError(
            f"Posterior raw bounds contain non-finite values at indices: {bad}. "
            "Check inv_softplus(0.0); use a small positive lower bound such as 1e-8."
        )

    if np.any(width <= 0):
        bad = np.where(width <= 0)[0].tolist()
        raise ValueError(f"Posterior raw bounds have upper <= lower at indices: {bad}")

    unit = (theta - lower) / width
    return np.clip(unit, eps, 1.0 - eps)


def _is_softplus_raw_parameter(name: str) -> bool:
    """Parameters stored in theta as raw softplus coordinates."""
    name = str(name)

    return (
            name.startswith("c_k[")
            or name.startswith("A_i[")
            or name.startswith("B_i[")
            or name.startswith("C_i[")
            or name.startswith("D_i[")
            or name.startswith("Dp_i[")
            or name.startswith("E_i[")
            or name == "tf_scale"
    )


def _raw_theta_samples_to_physical_df(
        theta_raw_samples: np.ndarray,
        names: Sequence[str],
) -> pd.DataFrame:
    """Convert raw posterior theta samples to physical parameter samples."""
    theta_raw_samples = np.asarray(theta_raw_samples, dtype=np.float64)

    out = {}

    for i, name in enumerate(names):
        if _is_softplus_raw_parameter(name):
            from networkmodel import parameterisation as _P

            out[name] = _P.to_physical_np(theta_raw_samples[:, i])
        else:
            out[name] = theta_raw_samples[:, i]

    return pd.DataFrame(out)


def _assert_physical_samples_valid(sample_df: pd.DataFrame, names: Sequence[str]) -> None:
    """Check that softplus-constrained parameters are non-negative after transform."""
    cols = [
        name for name in names
        if name in sample_df.columns and _is_softplus_raw_parameter(name)
    ]

    if not cols:
        return

    mins = sample_df[cols].min(axis=0)
    bad = mins[mins < -1e-12]

    if not bad.empty:
        raise RuntimeError(
            "Physical posterior samples contain negative values after softplus "
            f"conversion: {bad.to_dict()}"
        )


def run_numpyro_posterior(
        ctx: InferenceContext,
        *,
        num_warmup: int = 20,
        num_samples: int = 30,
        seed: int = 0,
        num_chains: int = 1,
        chain_method: str = "sequential",
) -> dict:
    """Sample with NumPyro NUTS and write the posterior tables and plots under ``ctx.output_dir``.

    The model as coded: ``theta_unit`` ~ Uniform(0, 1) per coordinate, mapped to raw θ = lower + (upper − lower) ·
    theta_unit (fixed coordinates set to their clipped fixed values); ``sigma`` ~ Exponential(1); the factor
    −0.5 · objective(θ) / (sigma² + 1e-6). NUTS is initialised at ``ctx.theta0`` mapped into the unit box. Physical
    samples use the parameterisation's transform for the positive parameter groups. The summaries report ess as the
    number of samples and r_hat as NaN.

    Writes ``posterior/posterior_samples.csv`` (physical), ``posterior_samples_raw.csv``, ``posterior_summary.csv``,
    ``posterior_summary_raw.csv``, ``posterior_predictive.csv`` and, when available, ``posterior_extra_fields.json``.

    Args:
        ctx (InferenceContext): The objective, start and raw bounds.
        num_warmup (int): Warm-up iterations.
        num_samples (int): Samples per chain.
        seed (int): PRNG seed.
        num_chains (int): Number of chains.
        chain_method (str): NumPyro chain method.

    Returns:
        dict: samples, raw_samples, summary, raw_summary, posterior_predictive (DataFrames) and output_dir.

    Raises:
        RuntimeError: If NumPyro is not installed, raw samples leave the bounds, or physical samples are negative.
        ValueError: If the raw bounds are not finite or have upper <= lower.
    """
    try:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:
        raise RuntimeError(
            "NumPyro posterior inference requires the optional 'numpyro' dependency. "
            "Install numpyro to run posterior analysis."
        ) from exc

    out = Path(ctx.output_dir) / "posterior"
    plot_dir = Path(ctx.output_dir) / "plots" / "posterior"
    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    names = _param_names(len(ctx.theta0), ctx.parameter_names)

    lower_raw_np = np.asarray(ctx.lower, dtype=np.float64).copy()
    upper_raw_np = np.asarray(ctx.upper, dtype=np.float64).copy()
    theta0_raw_np = np.asarray(ctx.theta0, dtype=np.float64).copy()

    width_raw_np = upper_raw_np - lower_raw_np

    if np.any(~np.isfinite(lower_raw_np)) or np.any(~np.isfinite(upper_raw_np)):
        bad = np.where(~np.isfinite(lower_raw_np) | ~np.isfinite(upper_raw_np))[0]
        bad_names = [names[i] for i in bad]
        raise ValueError(
            "Posterior raw bounds contain non-finite values for parameters: "
            f"{bad_names}. "
            "Likely cause: inv_softplus(0.0). Use lower bound 1e-8 instead of 0.0."
        )

    if np.any(width_raw_np <= 0):
        bad = np.where(width_raw_np <= 0)[0]
        bad_names = [names[i] for i in bad]
        raise ValueError(
            f"Posterior raw bounds have upper <= lower for parameters: {bad_names}"
        )

    theta_unit_center_np = _theta_to_unit_interval(
        theta0_raw_np,
        lower_raw_np,
        upper_raw_np,
    )

    lower_raw = jnp.asarray(lower_raw_np, dtype=jnp.float64)
    upper_raw = jnp.asarray(upper_raw_np, dtype=jnp.float64)
    width_raw = upper_raw - lower_raw

    theta_unit_center = jnp.asarray(theta_unit_center_np, dtype=jnp.float64)

    if ctx.fixed_mask is not None:
        fixed_mask_np = np.asarray(ctx.fixed_mask, dtype=bool)
    else:
        fixed_mask_np = None

    if ctx.fixed_values is not None:
        fixed_values_raw_np = np.clip(
            np.asarray(ctx.fixed_values, dtype=np.float64),
            lower_raw_np,
            upper_raw_np,
        )
    else:
        fixed_values_raw_np = None

    def model():
        """NumPyro model: unit-box θ, sigma ~ Exponential(1), objective factor (see the enclosing docstring)."""
        # Sample in unit box, then map into valid raw softplus-theta bounds.
        theta_unit = numpyro.sample(
            "theta_unit",
            dist.Uniform(
                jnp.zeros_like(lower_raw),
                jnp.ones_like(upper_raw),
            ).to_event(1),
        )

        theta_raw = lower_raw + width_raw * theta_unit

        if fixed_mask_np is not None and fixed_values_raw_np is not None:
            fixed_mask = jnp.asarray(fixed_mask_np, dtype=bool)
            fixed_values_raw = jnp.asarray(fixed_values_raw_np, dtype=jnp.float64)
            theta_raw = jnp.where(fixed_mask, fixed_values_raw, theta_raw)

        sigma = numpyro.sample("sigma", dist.Exponential(1.0))

        # Important:
        # objective_fun expects raw softplus theta, not physical theta.
        objective = ctx.objective_fun(theta_raw)

        numpyro.deterministic("theta_raw", theta_raw)
        numpyro.deterministic("scalar_objective", objective)

        numpyro.factor(
            "objective_likelihood",
            -0.5 * objective / (sigma * sigma + 1e-6),
        )

    kernel = NUTS(
        model,
        init_strategy=numpyro.infer.init_to_value(
            values={"theta_unit": theta_unit_center}
        ),
    )

    mcmc = MCMC(
        kernel,
        num_warmup=int(num_warmup),
        num_samples=int(num_samples),
        num_chains=int(num_chains),
        chain_method=chain_method,
        progress_bar=True,
    )

    mcmc.run(jax.random.PRNGKey(int(seed)))

    extra_fields = mcmc.get_extra_fields(group_by_chain=False)
    if extra_fields:
        diagnostics = {}
        for key, value in extra_fields.items():
            arr = np.asarray(value)
            if arr.ndim <= 1:
                diagnostics[key] = arr.tolist()

        with open(out / "posterior_extra_fields.json", "w") as f:
            json.dump(diagnostics, f, indent=2)

    samples = mcmc.get_samples(group_by_chain=False)

    if "theta_raw" in samples:
        theta_raw_samples = np.asarray(samples["theta_raw"], dtype=np.float64)
    else:
        theta_unit_samples = np.asarray(samples["theta_unit"], dtype=np.float64)
        theta_raw_samples = lower_raw_np + width_raw_np * theta_unit_samples

        if fixed_mask_np is not None and fixed_values_raw_np is not None:
            theta_raw_samples[:, fixed_mask_np] = fixed_values_raw_np[fixed_mask_np]

    # Safety check: raw samples must stay inside raw bounds.
    theta_raw_min = theta_raw_samples.min(axis=0)
    theta_raw_max = theta_raw_samples.max(axis=0)

    below = theta_raw_min < (lower_raw_np - 1e-10)
    above = theta_raw_max > (upper_raw_np + 1e-10)

    if np.any(below) or np.any(above):
        bad = np.where(below | above)[0]
        bad_names = [names[i] for i in bad]
        raise RuntimeError(
            "Raw posterior samples escaped saved raw bounds for parameters: "
            f"{bad_names}"
        )

    raw_sample_df = pd.DataFrame(theta_raw_samples, columns=names)
    raw_sample_df["sigma"] = np.asarray(samples["sigma"], dtype=np.float64)

    if "scalar_objective" in samples:
        raw_sample_df["scalar_objective"] = np.asarray(
            samples["scalar_objective"],
            dtype=np.float64,
        )

    raw_sample_df["data_mode"] = ctx.mode.data_mode
    raw_sample_df.to_csv(out / "posterior_samples_raw.csv", index=False)

    # Main posterior output: physical biological parameter scale.
    sample_df = _raw_theta_samples_to_physical_df(theta_raw_samples, names)

    sample_df["sigma"] = np.asarray(samples["sigma"], dtype=np.float64)

    if "scalar_objective" in samples:
        sample_df["scalar_objective"] = np.asarray(
            samples["scalar_objective"],
            dtype=np.float64,
        )

    sample_df["data_mode"] = ctx.mode.data_mode

    _assert_physical_samples_valid(sample_df, names)

    sample_df.to_csv(out / "posterior_samples.csv", index=False)

    summary_rows = []

    for col in names + ["sigma"]:
        vals = sample_df[col].to_numpy(dtype=np.float64)

        summary_rows.append(
            {
                "parameter": col,
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "sd": float(vals.std(ddof=0)),
                "ci_05": float(np.quantile(vals, 0.05)),
                "ci_95": float(np.quantile(vals, 0.95)),
                "ess": float(len(vals)),
                "r_hat": np.nan,
                "data_mode": ctx.mode.data_mode,
                "scale": "physical",
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "posterior_summary.csv", index=False)

    raw_summary_rows = []

    for col in names + ["sigma"]:
        vals = raw_sample_df[col].to_numpy(dtype=np.float64)

        raw_summary_rows.append(
            {
                "parameter": col,
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "sd": float(vals.std(ddof=0)),
                "ci_05": float(np.quantile(vals, 0.05)),
                "ci_95": float(np.quantile(vals, 0.95)),
                "ess": float(len(vals)),
                "r_hat": np.nan,
                "data_mode": ctx.mode.data_mode,
                "scale": "raw_softplus",
            }
        )

    raw_summary = pd.DataFrame(raw_summary_rows)
    raw_summary.to_csv(out / "posterior_summary_raw.csv", index=False)

    if "scalar_objective" in sample_df.columns:
        predictive = sample_df[["scalar_objective", "data_mode"]].copy()
    else:
        predictive = pd.DataFrame({"data_mode": [ctx.mode.data_mode]})

    predictive.to_csv(out / "posterior_predictive.csv", index=False)

    _plot_posterior(sample_df, summary, plot_dir)

    return {
        "samples": sample_df,
        "raw_samples": raw_sample_df,
        "summary": summary,
        "raw_summary": raw_summary,
        "posterior_predictive": predictive,
        "output_dir": out,
    }


def _run_single_numpyro_chain_process(
        ctx: InferenceContext,
        *,
        chain_id: int,
        seed: int,
        num_warmup: int,
        num_samples: int,
        base_output_dir: str | Path,
) -> None:
    """Run one independent NumPyro NUTS chain in one OS process.

    Uses single-chain sequential NumPyro to avoid Diffrax closure-conversion issues
    from NumPyro's internal parallel chain mode.
    """
    chain_out = Path(base_output_dir) / "posterior_chains" / f"chain_{chain_id:03d}"
    chain_out.mkdir(parents=True, exist_ok=True)

    child_ctx = replace(ctx, output_dir=chain_out)

    try:
        run_numpyro_posterior(
            child_ctx,
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            seed=int(seed) + int(chain_id),
            num_chains=1,
            chain_method="sequential",
        )

        status = {
            "chain_id": int(chain_id),
            "seed": int(seed) + int(chain_id),
            "success": True,
            "failure_reason": "",
            "posterior_samples": str(chain_out / "posterior" / "posterior_samples.csv"),
            "posterior_summary": str(chain_out / "posterior" / "posterior_summary.csv"),
        }

    except Exception as exc:
        status = {
            "chain_id": int(chain_id),
            "seed": int(seed) + int(chain_id),
            "success": False,
            "failure_reason": str(exc),
            "posterior_samples": "",
            "posterior_summary": "",
        }

    with open(chain_out / "chain_status.json", "w") as f:
        json.dump(status, f, indent=2)


def run_numpyro_posterior_standalone_processes(
        *,
        run_config_path: str | Path,
        output_dir: str | Path,
        num_warmup: int = 20,
        num_samples: int = 30,
        seed: int = 0,
        num_processes: int = 4,
        timeout_seconds: int | None = None,
) -> dict:
    """Run independent posterior chains as clean Python subprocesses.

    This avoids passing a live JAX/Diffrax objective through multiprocessing.
    Each subprocess rebuilds the objective from disk and runs one sequential NUTS chain.

    Chain ``i`` runs ``networkmodel.PosteriorWorker`` with seed ``seed + i``; the successful chains' samples are
    combined into ``posterior/posterior_samples.csv`` with a summary, a predictive table and the chain status table.

    Args:
        run_config_path (str | Path): The payload's ``posterior_run_config.json``.
        output_dir (str | Path): The run's output folder.
        num_warmup (int): Warm-up iterations per chain.
        num_samples (int): Samples per chain.
        seed (int): Base seed.
        num_processes (int): Number of chains (one process each).
        timeout_seconds (int | None): Per-chain timeout; None or 0 reads ``POSTERIOR_CHAIN_TIMEOUT_SECONDS``
            (0 = none). A chain past it is terminated.

    Returns:
        dict: samples, summary, posterior_predictive, chain_status (DataFrames) and output_dir.

    Raises:
        RuntimeError: If no chain succeeded.
    """
    run_config_path = Path(run_config_path)
    output_dir = Path(output_dir)

    chains_root = output_dir / "posterior_chains"
    out = output_dir / "posterior"
    plot_dir = output_dir / "plots" / "posterior"

    chains_root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_proc = max(1, int(num_processes))
    timeout_seconds = timeout_seconds or int(os.environ.get("POSTERIOR_CHAIN_TIMEOUT_SECONDS", "0") or 0)

    logger.info(
        "[Posterior] Launching %d standalone posterior worker subprocesses.",
        n_proc,
    )

    procs = []

    for chain_id in range(n_proc):
        chain_log = chains_root / f"chain_{chain_id:03d}" / "worker_stdout_stderr.log"
        chain_log.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-m",
            "networkmodel.PosteriorWorker",
            "--run-config",
            str(run_config_path),
            "--chain-id",
            str(chain_id),
            "--seed",
            str(int(seed) + chain_id),
            "--num-warmup",
            str(int(num_warmup)),
            "--num-samples",
            str(int(num_samples)),
        ]

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

        fh = open(chain_log, "w")

        logger.info("[Posterior] Starting chain %d: %s", chain_id, " ".join(cmd))

        p = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
            env=env,
        )

        procs.append((chain_id, p, fh, chain_log))

    statuses = []

    for chain_id, p, fh, chain_log in procs:
        try:
            if timeout_seconds > 0:
                return_code = p.wait(timeout=timeout_seconds)
            else:
                return_code = p.wait()

        except subprocess.TimeoutExpired:
            logger.error("[Posterior] Chain %d exceeded timeout; terminating.", chain_id)
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            return_code = p.returncode if p.returncode is not None else -9

        finally:
            fh.close()

        status_path = chains_root / f"chain_{chain_id:03d}" / "chain_status.json"

        if status_path.exists():
            with open(status_path) as f:
                status = json.load(f)
        else:
            status = {
                "chain_id": chain_id,
                "pid": p.pid,
                "seed": int(seed) + chain_id,
                "success": False,
                "state": "missing_status",
                "failure_reason": "chain_status.json was not written",
                "posterior_samples": "",
                "posterior_summary": "",
            }

        status["return_code"] = int(return_code)
        status["worker_log"] = str(chain_log)
        statuses.append(status)

    status_df = pd.DataFrame(statuses)
    status_df.to_csv(out / "posterior_chain_status.csv", index=False)

    failed = status_df[(status_df["success"] != True) | (status_df["return_code"] != 0)]
    if len(failed) > 0:
        logger.warning(
            "[Posterior] %d/%d standalone posterior chains failed. "
            "See posterior/posterior_chain_status.csv.",
            len(failed),
            n_proc,
        )

    sample_dfs = []

    for status in statuses:
        if not bool(status.get("success", False)):
            continue

        sample_path = status.get("posterior_samples", "")
        if not sample_path or not Path(sample_path).exists():
            continue

        df = pd.read_csv(sample_path)
        df.insert(0, "chain", int(status["chain_id"]))
        sample_dfs.append(df)

    if not sample_dfs:
        raise RuntimeError(
            "All standalone posterior chains failed. "
            "See posterior/posterior_chain_status.csv and posterior_chains/*/worker_stdout_stderr.log."
        )

    sample_df = pd.concat(sample_dfs, ignore_index=True)
    sample_df.to_csv(out / "posterior_samples.csv", index=False)

    parameter_cols = [
        c for c in sample_df.columns
        if c not in {"chain", "sigma", "scalar_objective", "data_mode"}
           and pd.api.types.is_numeric_dtype(sample_df[c])
    ]

    summary_rows = []
    for col in parameter_cols + ["sigma"]:
        if col not in sample_df.columns:
            continue

        vals = sample_df[col].to_numpy(dtype=np.float64)

        summary_rows.append(
            {
                "parameter": col,
                "mean": vals.mean(),
                "median": np.median(vals),
                "sd": vals.std(ddof=0),
                "ci_05": np.quantile(vals, 0.05),
                "ci_95": np.quantile(vals, 0.95),
                "ess": float(len(vals)),
                "r_hat": np.nan,
                "data_mode": sample_df["data_mode"].iloc[0] if "data_mode" in sample_df else "",
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "posterior_summary.csv", index=False)

    if "scalar_objective" in sample_df.columns:
        predictive = sample_df[["chain", "scalar_objective", "data_mode"]].copy()
    else:
        predictive = pd.DataFrame({"data_mode": [sample_df["data_mode"].iloc[0]] if "data_mode" in sample_df else [""]})

    predictive.to_csv(out / "posterior_predictive.csv", index=False)

    _plot_posterior(sample_df, summary, plot_dir)

    logger.info(
        "[Posterior] Standalone posterior complete. Successful chains: %d/%d. Combined samples: %d.",
        len(sample_dfs),
        n_proc,
        len(sample_df),
    )

    return {
        "samples": sample_df,
        "summary": summary,
        "posterior_predictive": predictive,
        "chain_status": status_df,
        "output_dir": out,
    }


def _safe_plot_name(name: str, max_len: int = 140) -> str:
    """Make parameter names safe for filenames."""
    safe = (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace("[", "_")
        .replace("]", "_")
        .replace("(", "_")
        .replace(")", "_")
        .replace(",", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace(";", "_")
    )
    return safe[:max_len]


def _smooth_density_1d(values: np.ndarray, grid_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Small NumPy-only Gaussian KDE.

    Avoids scipy/seaborn dependency.
    Returns x_grid, density.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])

    if values.size == 1 or np.allclose(values, values[0]):
        center = float(values[0])
        span = max(abs(center) * 0.05, 1e-3)
        x_grid = np.linspace(center - span, center + span, grid_size)
        density = np.exp(-0.5 * ((x_grid - center) / (span / 4.0)) ** 2)
        density = density / max(float(density.max()), 1e-12)
        return x_grid, density

    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin

    pad = 0.1 * span
    x_grid = np.linspace(vmin - pad, vmax + pad, grid_size)

    sd = float(np.std(values, ddof=1))
    n = values.size

    # Silverman's rule. Safe fallback for near-zero variance.
    bandwidth = 1.06 * sd * (n ** (-1.0 / 5.0))
    bandwidth = max(bandwidth, span / 200.0, 1e-8)

    z = (x_grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * z * z).mean(axis=1)
    density = density / (bandwidth * np.sqrt(2.0 * np.pi))

    max_density = float(np.max(density))
    if max_density > 0:
        density = density / max_density

    return x_grid, density


def _plot_ridgeline_parameter_distributions(
        samples: pd.DataFrame,
        summary: pd.DataFrame,
        plot_dir: Path,
        *,
        max_params_per_fig: int = 25,
        include_sigma: bool = False,
) -> None:
    """Plot elegant batched ridgeline posterior distributions.

    Each parameter is normalized to its own posterior range on the x-axis.
    This makes the plot readable even when parameters have very different scales.
    Individual density plots still preserve the real parameter scale.
    """
    ridge_dir = plot_dir / "ridge"
    ridge_dir.mkdir(parents=True, exist_ok=True)

    if summary.empty or "parameter" not in summary.columns:
        logger.warning("[Posterior] Empty summary; skipping ridgeline posterior plot.")
        return

    params = [
        str(p)
        for p in summary["parameter"].astype(str).tolist()
        if str(p) in samples.columns
           and pd.api.types.is_numeric_dtype(samples[str(p)])
    ]

    if not include_sigma:
        params = [p for p in params if p != "sigma"]

    if not params:
        logger.warning("[Posterior] No numeric parameters available for ridgeline plot.")
        return

    batches = [
        params[i:i + max_params_per_fig]
        for i in range(0, len(params), max_params_per_fig)
    ]

    for batch_id, batch in enumerate(batches):
        fig_height = max(6.0, 0.38 * len(batch) + 1.5)
        fig, ax = plt.subplots(figsize=(11, fig_height))

        y_positions = np.arange(len(batch))[::-1]

        for y, param in zip(y_positions, batch):
            values = samples[param].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]

            if values.size == 0:
                continue

            vmin = float(np.min(values))
            vmax = float(np.max(values))

            if np.isclose(vmin, vmax):
                x_norm = np.linspace(0.45, 0.55, 256)
                density = np.exp(-0.5 * ((x_norm - 0.5) / 0.015) ** 2)
                density = density / max(float(density.max()), 1e-12)
            else:
                x_grid, density = _smooth_density_1d(values)
                x_norm = (x_grid - vmin) / (vmax - vmin)
                x_norm = np.clip(x_norm, 0.0, 1.0)

            ridge_height = 0.75
            y_curve = y + ridge_height * density

            ax.fill_between(
                x_norm,
                y,
                y_curve,
                alpha=0.55,
                linewidth=0.0,
            )

            ax.plot(
                x_norm,
                y_curve,
                linewidth=1.0,
            )

            q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95])

            if not np.isclose(vmin, vmax):
                q05n = (q05 - vmin) / (vmax - vmin)
                q50n = (q50 - vmin) / (vmax - vmin)
                q95n = (q95 - vmin) / (vmax - vmin)

                ax.plot(
                    [q05n, q95n],
                    [y + 0.05, y + 0.05],
                    linewidth=2.0,
                )

                ax.scatter(
                    [q50n],
                    [y + 0.05],
                    s=18,
                    zorder=3,
                )

            ax.text(
                1.03,
                y + 0.05,
                f"median={q50:.3g}",
                va="center",
                ha="left",
                fontsize=8,
            )

        ax.set_yticks(y_positions)
        ax.set_yticklabels(batch, fontsize=8)

        ax.set_xlim(0.0, 1.22)
        ax.set_xlabel("Normalized posterior range per parameter")
        ax.set_title("Posterior parameter distributions")
        ax.set_frame_on(False)

        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            ridge_dir / f"posterior_ridge_{batch_id:03d}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def _plot_posterior(samples: pd.DataFrame, summary: pd.DataFrame, plot_dir: Path) -> None:
    """Trace and density plots per numeric parameter, a ridgeline plot and a credible-interval plot."""
    density_dir = plot_dir / "density"
    density_dir.mkdir(parents=True, exist_ok=True)

    if summary.empty or "parameter" not in summary.columns:
        logger.warning("[Posterior] Empty posterior summary; skipping posterior plots.")
        return

    plot_cols = [
        str(p) for p in summary["parameter"].astype(str).tolist()
        if str(p) in samples.columns
           and pd.api.types.is_numeric_dtype(samples[str(p)])
    ]

    for col in plot_cols:
        values = samples[col].to_numpy(dtype=np.float64)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(values)
        ax.set_title(f"trace {col}")
        ax.set_xlabel("sample")
        ax.set_ylabel(col)
        fig.tight_layout()
        fig.savefig(density_dir / f"trace_{col}.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(values, bins=15)
        ax.set_title(f"posterior {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("frequency")
        fig.tight_layout()
        fig.savefig(density_dir / f"density_{col}.png", dpi=300)
        plt.close(fig)

    summary_plot = summary[
        summary["parameter"].astype(str).isin(plot_cols)
    ].copy()

    if summary_plot.empty:
        logger.warning("[Posterior] No numeric posterior parameters available for interval plot.")
        return

    n_params = len(summary_plot)

    fig_width = max(10, 0.75 * n_params)
    fig_height = 5

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    x = np.arange(n_params)

    median = summary_plot["median"].to_numpy(dtype=np.float64)
    ci_05 = summary_plot["ci_05"].to_numpy(dtype=np.float64)
    ci_95 = summary_plot["ci_95"].to_numpy(dtype=np.float64)

    ax.errorbar(
        x,
        median,
        yerr=[
            median - ci_05,
            ci_95 - median,
        ],
        fmt="o",
        capsize=4,
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        summary_plot["parameter"].astype(str),
        rotation=60,
        ha="right",
        rotation_mode="anchor",
    )

    ax.set_ylabel("posterior median and 90% interval")
    ax.set_xlabel("parameter")

    ax.margins(x=0.03)

    fig.subplots_adjust(
        bottom=0.35,
        left=0.08,
        right=0.98,
        top=0.92,
    )

    fig.savefig(plot_dir / "credible_intervals.png", dpi=300)
    plt.close(fig)

    _plot_ridgeline_parameter_distributions(
        samples=samples,
        summary=summary,
        plot_dir=plot_dir,
        max_params_per_fig=25,
        include_sigma=False,
    )
