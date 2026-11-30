"""Optimizer coordinate of the positive model parameters (T1.1, owner DECISIONS_M2 item 3).

"softplus" (default): θ = softplus⁻¹(k), k = softplus(θ) — the coordinate used before T1.1; every call site keeps its
previous implementation in this mode (bit-identical).
"log": θ = ln k, k = exp(θ) — rates and scales optimised on the log scale; bounds are ln of the same physical box,
starts are the same log-uniform physical draws, and priors act on physical values (unchanged).

The mode is global per process: the runner sets it from [networkmodel] parameterisation / --parameterisation and
records it in metadata.json effective_settings; rebuilds (profiles, posterior) set it from the run's own record
(missing = "softplus").
"""
from __future__ import annotations

import numpy as np

MODES = ("softplus", "log")
_MODE: str | None = None


def set_mode(mode: str) -> None:
    global _MODE
    if mode not in MODES:
        raise ValueError(f"parameterisation must be one of {MODES}, got {mode!r}")
    _MODE = str(mode)


def set_mode_from_run(run_dir) -> str:
    """Set the mode recorded by a finished run (metadata.json effective_settings.parameterisation; missing =
    "softplus", the coordinate of every run before T1.1). Every reader of raw θ from a run folder must call this
    (review M1: otherwise the CURRENT config decides)."""
    import json
    from pathlib import Path

    p = Path(run_dir) / "metadata.json"
    eff = (json.loads(p.read_text(encoding="utf-8")).get("effective_settings") or {}) if p.is_file() else {}
    mode = str(eff.get("parameterisation", "softplus"))
    set_mode(mode)
    return mode


def get_mode() -> str:
    global _MODE
    if _MODE is None:
        try:
            from networkmodel.config import PARAMETERISATION

            _MODE = str(PARAMETERISATION)
        except Exception:  # pragma: no cover - config not importable in isolation
            _MODE = "softplus"
        if _MODE not in MODES:
            raise ValueError(f"[networkmodel] parameterisation must be one of {MODES}, got {_MODE!r}")
    return _MODE


def is_log() -> bool:
    return get_mode() == "log"


def to_physical_np(theta, softplus_form: str = "log1p"):
    """Physical value(s) k from raw θ (NumPy). In softplus mode each call site keeps the formula it used before T1.1
    (bit-identity): "log1p" = log1p(exp(-|x|)) + max(x, 0) (BayesianInference, ProfileWorker) or "logaddexp" =
    logaddexp(0, x) (runner, parameter_status)."""
    x = np.asarray(theta, dtype=np.float64)
    if is_log():
        return np.exp(x)
    if softplus_form == "logaddexp":
        return np.logaddexp(0.0, x)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def to_raw_np(k):
    """Raw θ from physical k > 0 (NumPy; the stable inverse softplus in softplus mode)."""
    y = np.asarray(k, dtype=np.float64)
    if is_log():
        return np.log(y)
    return y + np.log(-np.expm1(-y))


def to_physical_jax(theta):
    """Physical value(s) k from raw θ (JAX)."""
    import jax
    import jax.numpy as jnp

    return jnp.exp(theta) if is_log() else jax.nn.softplus(theta)
