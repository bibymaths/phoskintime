"""Morris and Sobol under ``backend = "core"``: the core's designs, scan and estimators (``phoskintime_core.gsa``).

The estimators are SALib's definitions; the designs and bootstrap use the core's own random streams, so a seed does not
give SALib's or sbmlsim's points (statistical, not point, parity; owner decision 2026-12-30, rules in
``tests/test_core_gsa.py``). One analysis is one count of the area "gsa": where the package is missing or the core
refuses the model, the parameters or the observables, the caller's own engine computes it (reason logged and counted).
A failed sample is never a fallback."""
from __future__ import annotations

import numpy as np

from phoskintime.networkmodel.sim import core_runtime

AREA = "gsa"
#: sbmlsim's integrator tolerances of a design's scan
RTOL, ATOL = 1e-10, 1e-12
#: the estimators' bootstrap, as SALib's and sbmlsim's
CONF_LEVEL, RESAMPLES = 0.95, 100


def refuse(reason: str) -> None:
    """Log and count one analysis which the core does not compute."""
    core_runtime.fit_fallback(reason, 1, AREA)


def _gsa():
    """``phoskintime_core.gsa``, or None (reason logged)."""
    try:
        from phoskintime_core import gsa
    except ImportError as exc:
        refuse(f"phoskintime_core is not importable ({exc})")
        return None
    return gsa


# ------------------------------------------------------------------ the run's Morris (SALib's problem and response)

def morris_design(problem: dict, trajectories: int, levels: int, seed: int):
    """``(unit cube, samples in the problem's bounds)`` of a Morris design of an SALib ``problem``, or None."""
    gsa = _gsa()
    if gsa is None:
        return None
    from phoskintime_core._core import InputError, InvalidError, UnsupportedError

    bounds = np.asarray(problem["bounds"], dtype=float)
    try:
        unit = gsa.morris_sample(problem["num_vars"], int(trajectories), levels=int(levels), seed=int(seed),
                                 local_optimization=True)
        return unit, gsa.to_box(unit, bounds[:, 0], bounds[:, 1])
    except (UnsupportedError, InvalidError, InputError, ValueError) as exc:
        refuse(f"the core refuses the design: {exc}")
        return None


def morris_indices(unit: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """``mu``, ``mu_star``, ``sigma``, ``mu_star_conf`` of a scalar response of ``morris_design``, and count the
    analysis. ``levels=4`` in the estimator's step, whatever the design's levels: the run's analysis calls SALib's
    ``analyze`` without ``num_levels``, whose default is 4."""
    out = _gsa().morris_effects(unit, y, levels=4, conf_level=CONF_LEVEL, resamples=RESAMPLES, seed=int(seed))
    core_runtime.fit_used(1, AREA)
    return out


# ------------------------------------------------------------------ designs over an SBML model

class Scan:
    """The core's model of an SBML file for one analysis: ``of`` gives None where the core cannot take it."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def of(cls, sbml_path, parameters: list, selections: list) -> "Scan | None":
        from pathlib import Path

        found = core_runtime.ScanModel.of(Path(sbml_path).read_text(encoding="utf-8"))
        if found.model is None:
            refuse(found.reason)
            return None
        unknown = sorted(set(parameters) - set(found.model.constant_ids))
        if unknown:
            refuse(f"parameter ids that are no constant of the core model: {unknown[:5]}")
            return None
        missing = sorted(set(selections) - set(found.model.state_ids))
        if missing:
            refuse(f"observables that are no state of the core model: {missing[:5]}")
            return None
        return cls(found.model)

    def run(self, samples: np.ndarray, parameters: list, times: np.ndarray, selections: list, *, rtol: float,
            atol: float, threads: int = 0) -> tuple | None:
        """``(values [sample, time, selection], errors)``, NaN in a failed sample's rows, or None (refused)."""
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError

        try:
            out = self.model.scan(np.asarray(samples, float), list(parameters), np.asarray(times, float),
                                  selections=list(selections), t0=float(times[0]), rtol=float(rtol),
                                  atol=float(atol), method=core_runtime.METHOD, step_control="per_lane",
                                  threads=int(threads))
        except (UnsupportedError, InvalidError, InputError) as exc:
            refuse(f"the core refuses the call: {exc}")
            return None
        values = np.array(out["values"], dtype=float)
        errors = list(out["failed"])
        for i, error in enumerate(errors):
            if error:
                values[i] = np.nan
        return values, errors


def estimate(y: np.ndarray, d: int, estimator, keys: tuple, constant: float, rtol: float) -> dict:
    """``{key: (d, *elements)}`` of the outputs ``y`` ``(samples, *elements)``, element by element as sbmlsim's
    analysis: NaN where a sample failed, ``constant`` where the element varies only by the integrator's error,
    ``estimator((samples, k))`` elsewhere."""
    from sbmlsim.sensitivity.indices import CONSTANT_FACTOR, SMALLEST_RELATIVE_TOLERANCE

    flat = np.asarray(y, float).reshape(y.shape[0], -1)
    out = {k: np.full((d, flat.shape[1]), np.nan) for k in keys}
    usable = np.flatnonzero(np.isfinite(flat).all(axis=0))
    part = flat[:, usable]
    tolerance = CONSTANT_FACTOR * max(float(rtol), SMALLEST_RELATIVE_TOLERANCE)
    varying = np.ptp(part, axis=0) > tolerance * np.abs(part).max(axis=0) if usable.size else np.zeros(0, bool)
    for k in keys:
        out[k][:, usable[~varying]] = constant
    if varying.any():
        found = estimator(part[:, varying])
        for k in keys:
            out[k][:, usable[varying]] = found[k]
    return {k: v.reshape((d,) + y.shape[1:]) for k, v in out.items()}
