"""Multistart in parallel worker processes (final phase, A4; as TFOpt 0.2.0 tfopt/local/opt/workers.py).

Starts run in separate processes (multiprocessing "spawn"). While the pool starts, the parent sets thread limits in
the environment, so every worker starts with XLA, OpenMP and BLAS limited to ``threads`` threads (default 1) and the
workers do not oversubscribe the cores. Each worker rebuilds the fit's problem once from the run's model specification
(networkmodel.problem.load_problem: the run's inputs, recorded settings and priors_resolved.csv; the objective at
θ_start is checked against the fit's) and solves the starting points it is given with the run's optimizer. Each start keeps its own
start point (fixed by the parent) and seed label, and results are returned in start order, so the selection does not
depend on which worker finished first. This module imports nothing heavy at import time.
"""
from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
from pathlib import Path

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_CTX = None


@contextlib.contextmanager
def thread_limited_env(threads: int = 1):
    """Temporarily set the thread-limit environment (inherited by spawned workers).

    Sets every variable in ``THREAD_ENV`` to ``threads`` and adds ``--xla_cpu_multi_thread_eigen=false
    intra_op_parallelism_threads=<threads>`` to ``XLA_FLAGS``; the previous values are restored on exit.

    Args:
        threads (int): Threads per process.

    Yields:
        None: Control while the limits are set.
    """
    saved = {k: os.environ.get(k) for k in (*THREAD_ENV, "XLA_FLAGS")}
    try:
        for k in THREAD_ENV:
            os.environ[k] = str(int(threads))
        flags = " ".join(f for f in os.environ.get("XLA_FLAGS", "").split()
                         if not f.startswith(("--xla_cpu_multi_thread_eigen", "intra_op_parallelism_threads")))
        os.environ["XLA_FLAGS"] = (f"{flags} --xla_cpu_multi_thread_eigen=false "
                                   f"intra_op_parallelism_threads={int(threads)}").strip()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init(run_dir: str, config_path: str | None) -> None:
    """Worker initializer: the run's config, then the problem rebuilt from the run's model specification.

    Sets ``PHOSKINTIME_NETWORKMODEL_CONFIG`` (if given), enables JAX float64 and stores the problem's context (prior on,
    θ0 = θ_start; output folder ``<run>/optimization/multistart_worker``) in the module global.

    Args:
        run_dir (str): The run folder (its model_spec/).
        config_path (str | None): The run's config file.
    """
    global _CTX
    if config_path:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = config_path
    import jax

    jax.config.update("jax_enable_x64", True)
    from networkmodel.problem import load_problem

    out = Path(run_dir) / "optimization" / "multistart_worker"
    out.mkdir(parents=True, exist_ok=True)
    problem = load_problem(run_dir)  # checks the objective at θ_start against model_spec/spec.json
    _CTX = problem.context(out, theta=problem.theta_start)


def _solve(item):
    """Solve one ``(start_id, seed, theta)`` start in a worker with ``BayesianInference._run_one_start``."""
    from networkmodel.BayesianInference import _run_one_start

    start_id, seed, theta = item
    return _run_one_start(_CTX, int(start_id), int(seed), theta)


def solve_starts_in_processes(run_dir, items, *, n_workers: int, threads: int = 1, on_result=None):
    """Solve every start in ``items`` in a "spawn" process pool and return the results in the order of ``items``.

    The pool uses ``min(n_workers, len(items))`` processes (at least 1), started under `thread_limited_env`.

    Args:
        run_dir (str | Path): The run folder, from whose model specification each worker rebuilds the problem.
        items (Iterable): ``(start_id, seed, theta)`` per start.
        n_workers (int): Maximum worker processes.
        threads (int): Thread limit per worker.
        on_result (Callable | None): Called in the parent as ``on_result(row, params)`` as soon as a start finishes
            (P4: per-start checkpoints), in completion order.

    Returns:
        list: ``(row, params)`` per start (the return value of ``BayesianInference._run_one_start``), in the order of
            ``items``.
    """
    import numpy as np

    items = [(int(i), int(s), np.asarray(t, dtype=np.float64)) for i, s, t in items]
    config_path = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    ctx = mp.get_context("spawn")
    with thread_limited_env(threads):
        pool = ctx.Pool(processes=max(1, min(int(n_workers), len(items))), initializer=_init,
                        initargs=(str(run_dir), config_path))
    try:
        out = [None] * len(items)
        for k, res in pool.imap_unordered(_solve_indexed, list(enumerate(items)), chunksize=1):
            out[k] = res
            if on_result is not None:
                on_result(*res)
        return out
    finally:
        pool.close()
        pool.join()


def _solve_indexed(pair):
    """Return ``(k, _solve(item))`` for an ``(k, item)`` pair, so unordered results can be put back in order."""
    k, item = pair
    return k, _solve(item)
