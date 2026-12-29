"""The optional phoskintime-core backend (run option ``backend = "core"``; default "sbmlsim": libroadrunner).

So far the core serves plain simulation (``SbmlModel.simulate``), the start state of the per-layer rule
(``initial_state``) and point evaluations (``SbmlModel.rates`` and ``values``). A model with initial assignments takes
``y0`` as its initial amounts in the core (``y0_mode="initial"``), as ``SbmlModel.start`` does; its point evaluations
stay on roadrunner where they read quantities evaluated at the start, which the core's ``rhs`` and ``values`` take no
start state for, and so does such a model's rest report. Steady states come from the core's rest search (not v0.7.x's
"newton"). Of the fit engines the SciPy one evaluates the core's problem (``fit_backend``) and "core" (``fit.fit_core``, taken for
"sbmlsim" under this backend) fits it with the core's optimizer; pyPESTO is AMICI's.
Under ``core`` a call goes back to roadrunner, with one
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
AREAS = ("simulation", "point_evaluation", "steady_state", "fit")
_USED = {a: {"core": 0, "sbmlsim": 0} for a in AREAS}
_REASONS: dict[str, dict] = {a: {} for a in AREAS}  # per area an ordered set of the fallback reasons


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
        for area in AREAS:
            _USED[area].update(core=0, sbmlsim=0)
            _REASONS[area].clear()


def record() -> dict:
    """Calls under ``backend = "core"`` since ``reset``, in this process only (not in pool workers): per area how
    many each backend computed, and why roadrunner was used."""
    with _LOCK:
        return {"requested": "core",
                **{a: {**_USED[a], "fallback_reasons": list(_REASONS[a])} for a in AREAS}}


def fit_problem(petab_v1_dir, settings):
    """phoskintime-core's problem of the run's PEtab v1 export, initialised with sbmlsim's ``settings``: residuals,
    Jacobian and cost as sbmlsim's ``OptimizationProblem`` has them."""
    from phoskintime_core.backend import load_petab

    problem, _ = load_petab(petab_v1_dir)
    problem.initialize(settings)
    return problem


def fit_used(starts: int) -> None:
    """Count ``starts`` fitted on the core's problem."""
    with _LOCK:
        _USED["fit"]["core"] += starts


def fit_fallback(reason: str, starts: int) -> None:
    """Log and count a fit of ``starts`` which sbmlsim computes under ``backend = "core"``."""
    with _LOCK:
        _USED["fit"]["sbmlsim"] += starts
        _REASONS["fit"][reason] = None
    from phoskintime.config.logconf import setup_logger

    setup_logger(__name__).warning("[Backend] fit on sbmlsim, not the core: %s", reason)


def fit_backend(petab_v1_dir, settings, starts: int) -> str:
    """Who evaluates the problem of a fit under ``backend = "core"``: "core", or "sbmlsim" (logged and counted, per
    fit) when the package is not importable or the core refuses the problem, the settings or its run files."""
    try:
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError
        from phoskintime_core.runs import problem_records

        problem_records(fit_problem(petab_v1_dir, settings))
    except ImportError as exc:
        reason = f"phoskintime_core is not importable ({exc})"
    except (UnsupportedError, InvalidError, InputError) as exc:
        reason = f"the core refuses the problem: {exc}"
    else:
        fit_used(starts)
        return "core"
    fit_fallback(reason, starts)
    return "sbmlsim"


class CoreSimulator:
    """The core backend of one SBML model; built on the first simulation under ``backend = "core"``."""

    def __init__(self, sbml: str, plan, *, initial: bool, point_reason: str | None):
        """``initial``: the model has initial assignments, so ``y0`` is its initial amounts (``y0_mode="initial"``);
        ``point_reason``: why its point evaluations stay on roadrunner (None: the core takes them)."""
        self.model = None
        self.reason = None
        self.point_reason = point_reason
        self.y0_mode = "initial" if initial else "state"
        #: delay-chain stages: states of the core model after the System's, started at their initial assignments
        self._stages = list(getattr(plan, "rate_rules", None) or {})
        self._n = len(plan.state_map)
        #: the stages' values at the last time of the last ``simulate`` (stage id -> value)
        self.final_stages: dict = {}
        self._logged: set[str] = set()
        try:
            from phoskintime_core import Model
            from phoskintime_core._core import InvalidError, UnsupportedError  # not exported by the package
            from phoskintime_core.export import plan_extras
        except ImportError as exc:
            self.reason = f"phoskintime_core is not importable ({exc})"
            return
        try:
            self.model = Model.from_sbml(sbml, state_order=list(plan.state_map) + self._stages,
                                         breakpoints=plan_extras(plan)["breakpoints"])
        except (UnsupportedError, InvalidError) as exc:
            self.reason = f"the core refuses the model: {exc}"

    def _fallback(self, reason: str, area: str = "simulation") -> None:
        with _LOCK:
            _USED[area]["sbmlsim"] += 1
            _REASONS[area][reason] = None
            first = reason not in self._logged
            self._logged.add(reason)
        if first:
            from phoskintime.config.logconf import setup_logger

            setup_logger(__name__).warning("[Backend] %s on roadrunner, not the core: %s", area.replace("_", " "),
                                           reason)

    def _count(self, area: str) -> None:
        with _LOCK:
            _USED[area]["core"] += 1

    def _usable(self, constants: dict, area: str) -> bool:
        """Whether the core model takes these constants; else the reason is logged and counted."""
        if self.model is None:
            self._fallback(self.reason, area)
            return False
        unknown = sorted(set(constants) - set(self.model.constant_ids))
        if unknown:
            self._fallback(f"parameter ids that are no constant of the core model: {unknown[:5]}", area)
            return False
        return True

    def _point(self, constants: dict, call) -> np.ndarray | None:
        """``call(model)``, a point evaluation, or None: the caller uses roadrunner (reason logged)."""
        if self.model is not None and self.point_reason is not None:
            self._fallback(self.point_reason, "point_evaluation")
            return None
        if not self._usable(constants, "point_evaluation"):
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        try:
            out = call(self.model)
        except (UnsupportedError, InvalidError, InputError) as exc:  # an id the core does not select, among others
            self._fallback(f"the core refuses the call: {exc}", "point_evaluation")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        self._count("point_evaluation")
        return np.asarray(out, dtype=float)

    def rhs(self, constants: dict, t: float, y: np.ndarray) -> np.ndarray | None:
        """dy/dt at (t, y) in state order, or None (roadrunner)."""
        return self._point(constants, lambda m: m.rhs(float(t), y, constants=constants))

    def values(self, constants: dict, t: float, y: np.ndarray, ids: list) -> np.ndarray | None:
        """The values of ``ids`` at (t, y), or None (roadrunner)."""
        return self._point(constants, lambda m: m.values(float(t), y, list(ids), constants=constants))

    def _full(self, y0: np.ndarray) -> np.ndarray:
        """``y0`` with the delay-chain stages' entries, which their initial assignments replace."""
        y0 = np.asarray(y0, dtype=float)
        return np.concatenate([y0, np.zeros(len(self._stages))]) if self._stages else y0

    def initial_state(self, constants: dict, t0: float, y0: np.ndarray) -> np.ndarray | None:
        """The state a solve from ``y0`` starts at (initial assignments evaluated from it), or None: roadrunner."""
        out = self._point(constants, lambda m: m.initial_state(float(t0), constants=constants, y0=self._full(y0)))
        return None if out is None else out[:self._n]

    def steady_state(self, constants: dict, t0: float, guess: np.ndarray, *, tol: float, wall_time: float,
                     max_time: float | None) -> dict | None:
        """The core's rest search from ``guess`` with time held at ``t0`` (its result dict, ``y`` in PhosKinTime's
        state order or None when not accepted), or None: roadrunner. A state the core accepts only by its rounding
        floor, above PhosKinTime's max |dy/dt| <= ``tol``, is left to roadrunner. ``max_time``: a limit on simulated time
        the run set; the core has none (its ``max_time`` bounds a sum of continuation step sizes), so roadrunner."""
        if max_time is not None and self.model is not None:
            self._fallback("the run sets steady_state_max_time, which the core's rest search has no equivalent of",
                           "steady_state")
            return None
        if not self._usable(constants, "steady_state"):
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        try:
            res = self.model.steady_state(float(t0), self._full(guess), constants=constants, tol=float(tol),
                                          wall_time=float(wall_time))
        except (UnsupportedError, InvalidError, InputError) as exc:
            self._fallback(f"the core refuses the call: {exc}", "steady_state")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        if res["accepted"] and not res["max_abs_rate"] <= tol:
            self._fallback("the core accepts the rest state by its rounding floor, above the tolerance", "steady_state")
            return None
        self._count("steady_state")
        if res["y"] is not None:
            res["y"] = np.asarray(res["y"], dtype=float)[:self._n]
        return res

    def rest_report(self, constants: dict, t: float, y: np.ndarray) -> dict | None:
        """``Model.rest_report`` at (t, y), or None: roadrunner (also where the rates read quantities evaluated at
        the start, which the core would evaluate from ``y``)."""
        if self.model is not None and self.point_reason is not None:
            self._fallback(self.point_reason, "steady_state")
            return None
        if not self._usable(constants, "steady_state"):
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        try:
            out = self.model.rest_report(float(t), self._full(y), constants=constants)
        except (UnsupportedError, InvalidError, InputError) as exc:
            self._fallback(f"the core refuses the call: {exc}", "steady_state")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        self._count("steady_state")
        return dict(out)

    def simulate(self, constants: dict, t: np.ndarray, y0: np.ndarray, *, rtol: float, atol: float,
                 max_steps: int, selections: list | None = None) -> np.ndarray | None:
        """Rows at ``t`` (first time = start) from ``y0``, or None: the caller uses roadrunner (reason logged).
        ``selections``: the columns (default the states)."""
        if not self._usable(constants, "simulation"):
            return None
        if not np.all(np.diff(t) > 0.0):
            self._fallback("output times are not strictly ascending")
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        y0 = self._full(y0)
        width = None if selections is None else len(selections)
        if selections is not None and self._stages:
            selections = list(selections) + self._stages
        if selections is not None:  # an id the core does not select: seen here, before the solve
            try:
                self.model.values(float(t[0]), y0, list(selections), constants=constants)
            except (UnsupportedError, InvalidError, InputError) as exc:
                self._fallback(f"the core refuses the call: {exc}")
                return None
        try:
            out = self.model.simulate(t, constants=constants, y0=y0, t0=float(t[0]), selections=selections,
                                      y0_mode=self.y0_mode, rtol=float(rtol), atol=float(atol), method=METHOD,
                                      max_steps=int(max_steps))
        except (UnsupportedError, InvalidError) as exc:
            self._fallback(f"the core refuses the call: {exc}")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        self._count("simulation")
        out = np.asarray(out, dtype=float)
        if self._stages:  # without selections the stages follow the System's states, else the selected ids
            self.final_stages = dict(zip(self._stages, out[-1, -len(self._stages):]))
        return out[:, :self._n if width is None else width]
