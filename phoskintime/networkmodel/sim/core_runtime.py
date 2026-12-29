"""The optional phoskintime-core backend (run option ``backend = "core"``; default "sbmlsim": libroadrunner).

So far the core serves plain simulation only (``SbmlModel.simulate``): steady states, rates, rule values, exports and
fits stay on roadrunner / sbmlsim whatever ``backend`` says. Under ``core`` a call goes back to roadrunner, with one
logged line naming the reason, when ``phoskintime_core`` is not importable, when the core refuses the input
(``UnsupportedError``, ``InvalidError``) or when an adapter rule applies. A failed solve is never a fallback: it is
raised as ``RuntimeError``, as a failed CVODE solve is.

See Also:
    - ``CoreSimulator``: one model's core backend.
    - ``record``: what this process simulated with which backend (metadata.json "backend").
"""
from __future__ import annotations

import threading

import numpy as np

#: the core's integrator for these stiff systems
METHOD = "kencarp5"

_LOCK = threading.Lock()
_USED = {"core": 0, "sbmlsim": 0}
_REASONS: dict[str, None] = {}  # ordered set of the fallback reasons


def requested(sys) -> str:
    """The backend a System asks for: its ``backend`` (the run's option, ``build_run_system``), else its config's."""
    value = getattr(sys, "backend", None)
    if value is None:
        from phoskintime.networkmodel.run import config as _run_config

        value = _run_config.of(sys).OPTIONS.get("backend", "sbmlsim")
    return str(value)


def reset() -> None:
    """Forget the counts and reasons of ``record`` (the start of a run)."""
    with _LOCK:
        _USED.update(core=0, sbmlsim=0)
        _REASONS.clear()


def record() -> dict:
    """Simulations under ``backend = "core"`` since ``reset``, in this process only (not in pool workers):
    how many each backend computed, and why roadrunner was used."""
    with _LOCK:
        return {"requested": "core", "simulation": {**_USED, "fallback_reasons": list(_REASONS)}}


class CoreSimulator:
    """The core backend of one SBML model; built on the first simulation under ``backend = "core"``."""

    def __init__(self, sbml: str, plan, initial_reason: str | None):
        """``initial_reason``: why the model cannot take ``y0`` as its state in the core (None: it can)."""
        self.model = None
        self.reason = initial_reason
        self._logged: set[str] = set()
        if initial_reason is not None:
            return
        try:
            from phoskintime_core import Model
            from phoskintime_core._core import InvalidError, UnsupportedError  # not exported by the package
            from phoskintime_core.export import plan_extras
        except ImportError as exc:
            self.reason = f"phoskintime_core is not importable ({exc})"
            return
        try:
            self.model = Model.from_sbml(sbml, state_order=list(plan.state_map),
                                         breakpoints=plan_extras(plan)["breakpoints"])
        except (UnsupportedError, InvalidError) as exc:
            self.reason = f"the core refuses the model: {exc}"

    def _fallback(self, reason: str) -> None:
        with _LOCK:
            _USED["sbmlsim"] += 1
            _REASONS[reason] = None
            first = reason not in self._logged
            self._logged.add(reason)
        if first:
            from phoskintime.config.logconf import setup_logger

            setup_logger(__name__).warning("[Backend] simulation on roadrunner, not the core: %s", reason)

    def simulate(self, constants: dict, t: np.ndarray, y0: np.ndarray, *, rtol: float, atol: float,
                 max_steps: int) -> np.ndarray | None:
        """Rows at ``t`` (first time = start) from ``y0``, or None: the caller uses roadrunner (reason logged)."""
        if self.model is None:
            self._fallback(self.reason)
            return None
        unknown = sorted(set(constants) - set(self.model.constant_ids))
        if unknown:
            self._fallback(f"parameter ids that are no constant of the core model: {unknown[:5]}")
            return None
        if not np.all(np.diff(t) > 0.0):
            self._fallback("output times are not strictly ascending")
            return None
        from phoskintime_core._core import CoreError, InvalidError, UnsupportedError

        try:
            out = self.model.simulate(t, constants=constants, y0=y0, t0=float(t[0]), rtol=float(rtol),
                                      atol=float(atol), method=METHOD, max_steps=int(max_steps))
        except (UnsupportedError, InvalidError) as exc:
            self._fallback(f"the core refuses the call: {exc}")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        with _LOCK:
            _USED["core"] += 1
        return np.asarray(out, dtype=float)
