"""Compatibility entry point for the former hyperparameter scan (`run_hyperparameter_scan`).

The evolutionary scan is disabled in the JAXopt/Diffrax path: the function logs a deprecation warning and returns
the loss weights already set on ``args``.
"""
from __future__ import annotations

from config.logconf import setup_logger
from networkmodel.config import RESULTS_DIR

logger = setup_logger(log_dir=RESULTS_DIR)


def run_hyperparameter_scan(args, sys, loss_data, defaults, solver_times, runner, slices, xl, xu):
    """Return the loss weights from ``args`` without scanning (compatibility stub).

    Logs a ``[Deprecated Config]`` warning. All arguments except ``args`` are accepted for call compatibility and
    unused.

    Args:
        args (argparse.Namespace): Run arguments; ``lambda_protein``, ``lambda_phospho``, ``lambda_rna`` and
            ``lambda_prior`` are read if present.
        sys (System): Unused.
        loss_data (Any): Unused.
        defaults (Any): Unused.
        solver_times (Any): Unused.
        runner (Any): Unused.
        slices (Any): Unused.
        xl (Any): Unused.
        xu (Any): Unused.

    Returns:
        dict: ``lambda_protein``, ``lambda_phospho``, ``lambda_rna`` (default 1.0 each) and ``lambda_prior``
            (default 0.0).
    """
    logger.warning(
        "[Deprecated Config] hyperparameter_scan is accepted but legacy evolutionary scans are disabled in the JAXopt/Diffrax path.")
    return {
        "lambda_protein": getattr(args, "lambda_protein", 1.0),
        "lambda_phospho": getattr(args, "lambda_phospho", 1.0),
        "lambda_rna": getattr(args, "lambda_rna", 1.0),
        "lambda_prior": getattr(args, "lambda_prior", 0.0),
    }
