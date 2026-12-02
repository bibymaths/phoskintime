"""Inference utilities for PhosKinTime scalar JAXopt/Diffrax models.

The functions here operate on a caller-provided scalar JAX objective and numeric
parameter vectors. They are used by the networkmodel workflow and keep
pandas/matplotlib work outside differentiated functions.

Main entry points: ``InferenceContext`` (the objective, start, bounds and optimizer settings), ``run_multistart``
(multistart fit and start selection), ``run_profile_likelihood_standalone_processes`` (data-only profiles in
``networkmodel.ProfileWorker`` subprocesses, with checkpoints and reference refinement), ``run_profile_likelihood``
(in-process helper). The posterior is LK-2 (``networkmodel.bayes``, ``networkmodel.bayes_run``); the former NumPyro
pseudo-likelihood posterior of this module was removed (D1 C3/C4, D2 P7).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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
    problem from the run's model specification, ``payload`` = the run folder holding model_spec/, so its results are
    those of the sequential path), or "sequential".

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
        payload (str | Path | None): The run folder with ``model_spec/`` (required for "processes").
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
        raise ValueError("multistart_parallel = 'processes' needs the run folder with model_spec/")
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
        run_dir: str | Path,
        parameter_indices: Sequence[int],
        grid_size: int = 5,
        max_workers: int = 1,
        timeout_seconds: int | None = None,
        out_dir: str | Path | None = None,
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
        run_dir (str | Path): The run folder: its ``model_spec/`` defines the problem (every worker rebuilds it with
            ``networkmodel.problem.load_problem``).
        parameter_indices (Sequence[int]): Indices of the profiled parameters.
        grid_size (int): Grid size passed to each worker.
        max_workers (int): Parallel parameter workers.
        timeout_seconds (int | None): Timeout of the reference worker; None or 0 reads
            ``PROFILE_WORKER_TIMEOUT_SECONDS`` (0 = none).
        out_dir (str | Path | None): Folder of the outputs (``profiles/``, ``profile_workers/``,
            ``plots/profile_likelihood/``, ``profile_checkpoints/``). None: ``run_dir`` (the runner's in-run
            profiles); a post-hoc profile run (``phoskintime analyze profiles``) passes a folder under
            ``<run>/analysis/profiles/`` or outside the run, so a finished run is not changed (D2 P6).

    Returns:
        dict: summary (all profile points), worker_status, output_dir, reference and refinement.

    Raises:
        RuntimeError: If the reference worker fails or every parameter worker fails.
    """
    run_dir = Path(run_dir)
    output_dir = run_dir if out_dir is None else Path(out_dir)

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
            "--run-dir",
            str(run_dir),
        ]
        if out_dir is not None:  # post hoc: the outputs go to out_dir, the run folder is only read
            cmd += ["--out-dir", str(output_dir)]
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

    run_hash = checkpoint.run_fingerprint(run_dir)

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
        return checkpoint.run_fingerprint(run_dir) == run_hash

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
