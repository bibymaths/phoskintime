"""Shared PhosKinTime utilities.

Subpackages and modules: ``common.results`` (result-directory contract), ``common.external_results`` (KinOpt/TFOpt
file contract), ``common.bundle`` (dashboard bundles), ``common.frechet`` (Fréchet distance), ``common.utils``
(tables, display helpers), ``common.initial_conditions`` and ``common.jax_cache``.
"""


def format_duration(seconds):
    """Format a duration in seconds without importing heavy common utilities at package import time.

    Delegates to ``common.utils.display.format_duration``.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: E.g. ``"12.00 sec"``, ``"2.50 min"`` or ``"1.20 hr"``.
    """
    from common.utils.display import format_duration as _format_duration

    return _format_duration(seconds)
