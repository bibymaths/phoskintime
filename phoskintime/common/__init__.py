"""Shared PhosKinTime utilities.

Subpackages and modules: ``phoskintime.common.results`` (result-directory contract), ``phoskintime.common.external_results`` (KinOpt/TFOpt
file contract), ``phoskintime.common.bundle`` (dashboard bundles), ``phoskintime.common.frechet`` (Fréchet distance), ``phoskintime.common.utils``
(tables, display helpers) and ``phoskintime.common.initial_conditions``.
"""


def format_duration(seconds):
    """Format a duration in seconds without importing heavy common utilities at package import time.

    Delegates to ``phoskintime.common.utils.display.format_duration``.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: E.g. ``"12.00 sec"``, ``"2.50 min"`` or ``"1.20 hr"``.
    """
    from phoskintime.common.utils.display import format_duration as _format_duration

    return _format_duration(seconds)
