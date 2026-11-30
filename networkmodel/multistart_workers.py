"""Multistart in parallel worker processes (final phase, A4; as TFOpt 0.2.0 tfopt/local/opt/workers.py).

Starts run in separate processes (multiprocessing "spawn"). While the pool starts, the parent sets thread limits in
the environment, so every worker starts with XLA, OpenMP and BLAS limited to ``threads`` threads (default 1) and the
workers do not oversubscribe the cores. Each worker rebuilds the fit's objective once from the run's payload
(networkmodel.PosteriorObjective.build_networkmodel_posterior_context: the run's inputs, recorded settings and
priors_resolved.csv) and solves the starting points it is given with the run's optimizer. Each start keeps its own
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
    """Temporarily set the thread-limit environment (inherited by spawned workers)."""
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


def _init(payload: str, config_path: str | None) -> None:
    """Worker initializer: the run's config, then the objective rebuilt from the payload."""
    global _CTX
    if config_path:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = config_path
    import jax

    jax.config.update("jax_enable_x64", True)
    from networkmodel.PosteriorObjective import build_networkmodel_posterior_context

    out = Path(payload).parent / "multistart_worker"
    out.mkdir(parents=True, exist_ok=True)
    _CTX = build_networkmodel_posterior_context(payload, out, prior_off=False)


def _solve(item):
    from networkmodel.BayesianInference import _run_one_start

    start_id, seed, theta = item
    return _run_one_start(_CTX, int(start_id), int(seed), theta)


def solve_starts_in_processes(payload, items, *, n_workers: int, threads: int = 1):
    """[(row, params)] of every (start_id, seed, theta) in ``items``, in the order of ``items``."""
    import numpy as np

    items = [(int(i), int(s), np.asarray(t, dtype=np.float64)) for i, s, t in items]
    config_path = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    ctx = mp.get_context("spawn")
    with thread_limited_env(threads):
        pool = ctx.Pool(processes=max(1, min(int(n_workers), len(items))), initializer=_init,
                        initargs=(str(payload), config_path))
    try:
        out = [None] * len(items)
        for k, res in pool.imap_unordered(_solve_indexed, list(enumerate(items)), chunksize=1):
            out[k] = res
        return out
    finally:
        pool.close()
        pool.join()


def _solve_indexed(pair):
    k, item = pair
    return k, _solve(item)
