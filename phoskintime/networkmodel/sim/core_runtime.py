"""The optional phoskintime-core backend (run option ``backend = "core"``; default "sbmlsim": libroadrunner).

So far the core serves plain simulation (``SbmlModel.simulate``), the start state of the per-layer rule
(``initial_state``) and point evaluations (``SbmlModel.rates`` and ``values``). A model with initial assignments takes
``y0`` as its initial amounts in the core (``y0_mode="initial"``), as ``SbmlModel.start`` does; its point evaluations
and rest reports are given the start state of the model's last start, from which the quantities evaluated at the start
are read. Delay-chain stages hold, at a point, the values they have on roadrunner's instance. Steady states come from
the core's rest search (not v0.7.x's "newton"). Of the fit engines the SciPy one evaluates the core's problem (``fit_backend``) and "core" (``fit.fit_core``, taken for
"sbmlsim" under this backend) fits it with the core's optimizer; pyPESTO is AMICI's. The profile likelihoods take the
core for the reference refits (its optimizer) and for the residuals and exact Jacobian of the walk with restarts
(``uncertainty.profiles_sbmlsim``); walk "legacy" is sbmlsim's. The Laplace posterior and the empirical-Bayes inner
fits and variances take the core's problem, fit, Fisher information and Laplace approximation
(``uncertainty.posterior_sbmlsim``, ``uncertainty.empirical_bayes_sbmlsim``). The MCMC target is the core's batched log
density (``uncertainty.posterior_zeus``). The experiments of ``sim.run.simulate`` and the Explorer's scenarios, draws
and bands are the core's ``run_scenarios`` (``ScanModel``). ``sim.bands``' two band reductions and forward
sensitivities take the core on request (their argument ``backend``; ``band``, ``sensitivities``). Morris and Sobol
(the run's Morris, ``sim.sensitivity.by_observable``, ``analysis.temporal_sensitivity``) take the core's designs,
scan and estimators (``sim.core_gsa``).
Under ``core`` a call goes back to roadrunner, with one
logged line naming the reason, when ``phoskintime_core`` is not importable, when the core refuses the input
(``UnsupportedError``, ``InvalidError``) or when an adapter rule applies. A failed solve is never a fallback: it is
raised as ``RuntimeError``, as a failed CVODE solve is.

See Also:
    - ``CoreSimulator``: one model's core backend.
    - ``record``: what this process simulated with which backend (metadata.json "backend").
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import numpy as np

#: the core's integrator for these stiff systems
METHOD = "kencarp5"
#: how the core's solves reach the output times: "step" (the steps do not depend on the output times, so a time two
#: solves share gets the same value on any grid; owner decision 48) or "stop" (each output time ends a step). A
#: model the core refuses "step" for (state events, delay()) is solved with "stop".
OUTPUTS = "step"

_LOCK = threading.Lock()
AREAS = ("simulation", "point_evaluation", "steady_state", "fit", "profile", "laplace", "empirical_bayes", "mcmc", "scan",
         "sensitivity", "band", "gsa")
_USED = {a: {"core": 0, "sbmlsim": 0} for a in AREAS}
_REASONS: dict[str, dict] = {a: {} for a in AREAS}  # per area an ordered set of the fallback reasons


def requested(sys) -> str:
    """The backend a System asks for: its ``backend`` (the run's option, ``build_run_system``), else its config's."""
    value = getattr(sys, "backend", None)
    if value is None:
        from phoskintime.networkmodel.run import config as _run_config

        value = _run_config.of(sys).OPTIONS.get("backend", "sbmlsim")
    return str(value)


def configured_backend() -> str:
    """``[networkmodel] backend`` of the current config, "sbmlsim" without a config file: for tools which run on a
    fitted model, without a System (``phoskintime simulate``, the Explorer)."""
    from phoskintime.networkmodel.run import config as _run_config

    try:
        return str(_run_config.current().OPTIONS.get("backend", "sbmlsim"))
    except FileNotFoundError:
        return "sbmlsim"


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


def density_problem(petab_v1_dir):
    """phoskintime-core's compiled problem of a PEtab v1 export on the export's own parameter scales (ln θ parameters
    are ``lin``), for its batched log density; a noise that depends on estimated parameters is taken."""
    from phoskintime_core.backend import load
    from phoskintime_core.petab_import import from_petab

    return load(from_petab(petab_v1_dir))


def fit_used(starts: int, area: str = "fit") -> None:
    """Count ``starts`` fitted on the core's problem (``area`` "profile": refits of the profile likelihoods)."""
    with _LOCK:
        _USED[area]["core"] += starts


def fit_fallback(reason: str, starts: int, area: str = "fit") -> None:
    """Log and count a fit of ``starts`` which sbmlsim computes under ``backend = "core"``; ``area`` as ``fit_used``."""
    with _LOCK:
        _USED[area]["sbmlsim"] += starts
        _REASONS[area][reason] = None
    from phoskintime.config.logconf import setup_logger

    setup_logger(__name__).warning("[Backend] %s on sbmlsim, not the core: %s", area, reason)


def count_fallback(starts: int, area: str) -> None:
    """Add ``starts`` to sbmlsim's count of ``area``; ``fit_fallback`` has logged the reason."""
    with _LOCK:
        _USED[area]["sbmlsim"] += starts


def backend_problem(petab_v1_dir, settings, area: str, *, records: bool = False):
    """phoskintime-core's problem of a PEtab v1 export for ``area`` (``fit_problem``), or None: sbmlsim computes it
    (reason logged and counted). ``records``: the problem's run files must be writable too. A computed call is counted
    by the caller (``fit_used``)."""
    try:
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError
        from phoskintime_core.petab_import import Unsupported
        from phoskintime_core.runs import problem_records

        problem = fit_problem(petab_v1_dir, settings)
        if records:
            problem_records(problem)
    except ImportError as exc:
        fit_fallback(f"phoskintime_core is not importable ({exc})", 1, area)
    except (UnsupportedError, InvalidError, InputError, Unsupported) as exc:
        fit_fallback(f"the core refuses the problem: {exc}", 1, area)
    else:
        return problem
    return None


def fit_backend(petab_v1_dir, settings, starts: int, area: str = "fit") -> str:
    """Who evaluates the problem of a fit under ``backend = "core"``: "core", or "sbmlsim" (logged and counted, per
    fit) when the package is not importable or the core refuses the problem, the settings or its run files."""
    try:
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError
        from phoskintime_core.petab_import import Unsupported
        from phoskintime_core.runs import problem_records

        problem_records(fit_problem(petab_v1_dir, settings))
    except ImportError as exc:
        reason = f"phoskintime_core is not importable ({exc})"
    except (UnsupportedError, InvalidError, InputError, Unsupported) as exc:
        reason = f"the core refuses the problem: {exc}"
    else:
        fit_used(starts, area)
        return "core"
    fit_fallback(reason, starts, area)
    return "sbmlsim"


class ScanModel:
    """The core's model of one SBML document of an experiment (``sim.run``, the Explorer), kept for the next jobs."""

    #: models kept (``of``)
    KEPT = 4
    _kept: OrderedDict = OrderedDict()

    def __init__(self, sbml: str):
        self.model = None
        self.reason = None
        try:
            from phoskintime_core import Model
            from phoskintime_core._core import InputError, InvalidError, UnsupportedError
        except ImportError as exc:
            self.reason = f"phoskintime_core is not importable ({exc})"
            return
        try:
            self.model = Model.from_sbml(sbml)
        except (UnsupportedError, InvalidError, InputError) as exc:
            self.reason = f"the core refuses the model: {exc}"

    @classmethod
    def of(cls, sbml: str) -> "ScanModel":
        key = hashlib.sha256(sbml.encode()).hexdigest()
        with _LOCK:
            found = cls._kept.pop(key, None)
        found = found or cls(sbml)
        with _LOCK:
            cls._kept[key] = found
            while len(cls._kept) > cls.KEPT:
                cls._kept.popitem(last=False)
        return found

    def run(self, jobs: list, times, selections: list, *, rtol: float, atol: float, max_steps: int,
            threads: int = 0, cancel=None) -> np.ndarray | None:
        """``jobs`` = ``[(changes before the start, [(time, changes)])]`` (``sim.experiments.parameter_changes``), each
        simulated alone from the model's initial state at t = 0: an array [job, time, selection] at ``times``
        (strictly ascending), or None: the caller uses sbmlsim (reason logged, each job counted). A failed solve
        raises ``RuntimeError``; a true ``cancel()`` raises ``phoskintime_core.Cancelled``."""
        if self.model is None:
            fit_fallback(self.reason, len(jobs), "scan")
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError
        from phoskintime_core.scan import run_scenarios

        times = np.asarray(times, dtype=float)
        given = [{"model": self.model, "times": times, "constants": before, "selections": list(selections), "t0": 0.0,
                  "changes": [(t, v) for t, v in timed if t <= times[-1]]} for before, timed in jobs]
        try:
            out = run_scenarios(given, threads=int(threads), rtol=float(rtol), atol=float(atol), method=METHOD,
                                max_steps=int(max_steps), cancel=cancel)
        except (UnsupportedError, InvalidError, InputError) as exc:  # raised before any job runs
            fit_fallback(f"the core refuses the call: {exc}", len(jobs), "scan")
            return None
        except CoreError as exc:  # phoskintime_core.Cancelled is none: it is raised as it is
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        failed = next((r["error"] for r in out if r["error"]), None)
        if failed:
            raise RuntimeError(f"phoskintime-core: {failed}")
        fit_used(len(jobs), "scan")
        return np.stack([np.asarray(r["values"], dtype=float) for r in out])


def band(name: str, *args, **kwargs) -> tuple | None:
    """``phoskintime_core.<name>`` (``percentile_band``, ``delta_band``): ``(low, mid, high)``, or None: the caller
    uses numpy (reason logged and counted, area "band")."""
    try:
        import phoskintime_core
        from phoskintime_core._core import InputError, InvalidError, UnsupportedError
    except ImportError as exc:
        fit_fallback(f"phoskintime_core is not importable ({exc})", 1, "band")
        return None
    try:
        out = getattr(phoskintime_core, name)(*args, **kwargs)
    except (UnsupportedError, InvalidError, InputError) as exc:
        fit_fallback(f"the core refuses the call: {exc}", 1, "band")
        return None
    fit_used(1, "band")
    return tuple(np.asarray(x, dtype=float) for x in out)


def sensitivities(sbml: str, times, parameters: list, selections: list, *, rtol: float,
                  atol: float) -> np.ndarray | None:
    """d ``selections`` / d ``parameters`` at ``times`` from the model's initial state at ``times[0]``, an array
    [time, selection, parameter] (``Model.sensitivities``), or None: the caller uses sbmlsim (reason logged and
    counted, area "sensitivity"). A failed solve raises ``RuntimeError``."""
    scan = ScanModel.of(sbml)
    if scan.model is None:
        fit_fallback(scan.reason, 1, "sensitivity")
        return None
    from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

    times = np.asarray(times, dtype=float)
    try:
        _, jac = scan.model.sensitivities(times, list(parameters), selections=list(selections), t0=float(times[0]),
                                          rtol=float(rtol), atol=float(atol), method=METHOD)
    except (UnsupportedError, InvalidError, InputError) as exc:
        fit_fallback(f"the core refuses the call: {exc}", 1, "sensitivity")
        return None
    except CoreError as exc:
        raise RuntimeError(f"phoskintime-core: {exc}") from exc
    fit_used(1, "sensitivity")
    return np.asarray(jac, dtype=float)


class CoreSimulator:
    """The core backend of one SBML model; built on the first simulation under ``backend = "core"``."""

    def __init__(self, sbml: str, plan, *, initial: bool):
        """``initial``: the model has initial assignments, so ``y0`` is its initial amounts (``y0_mode="initial"``)."""
        self.model = None
        self.reason = None
        self.y0_mode = "initial" if initial else "state"
        #: delay-chain stages: states of the core model after the System's, started at their initial assignments
        self.stages = list(getattr(plan, "rate_rules", None) or {})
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
            self.model = Model.from_sbml(sbml, state_order=list(plan.state_map) + self.stages,
                                         breakpoints=sorted(set(plan_extras(plan)["breakpoints"])
                                                            | set(getattr(plan, "weight_knots", ()) or ())))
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

    def _start_of(self, start) -> dict:
        """The core's ``y0`` and ``y0_mode`` of the run a point belongs to (``start`` None: the model's)."""
        return {} if start is None else {"y0": self._full(start), "y0_mode": self.y0_mode}

    def rhs(self, constants: dict, t: float, y: np.ndarray, start, stages) -> np.ndarray | None:
        """dy/dt at (t, y) in state order, or None (roadrunner). ``start``: the start state of the run the point
        belongs to; ``stages``: the delay-chain stages' values at the point."""
        out = self._point(constants, lambda m: m.rhs(float(t), self._full(y, stages), constants=constants,
                                                     **self._start_of(start)))
        return None if out is None else out[:self._n]

    def values(self, constants: dict, t: float, y: np.ndarray, ids: list, start, stages) -> np.ndarray | None:
        """The values of ``ids`` at (t, y), or None (roadrunner); ``start`` and ``stages`` as ``rhs``."""
        return self._point(constants, lambda m: m.values(float(t), self._full(y, stages), list(ids),
                                                         constants=constants, **self._start_of(start)))

    def _full(self, y: np.ndarray, stages=None) -> np.ndarray:
        """``y`` with the delay-chain stages' entries: ``stages``, or zeros where initial assignments replace them."""
        y = np.asarray(y, dtype=float)
        if not self.stages:
            return y
        return np.concatenate([y, np.zeros(len(self.stages)) if stages is None else np.asarray(stages, dtype=float)])

    def initial_state(self, constants: dict, t0: float, y0: np.ndarray) -> np.ndarray | None:
        """The state a solve from ``y0`` starts at (initial assignments evaluated from it), or None: roadrunner."""
        out = self._point(constants, lambda m: m.initial_state(float(t0), constants=constants, y0=self._full(y0)))
        return None if out is None else out[:self._n]

    def steady_state(self, constants: dict, t0: float, guess: np.ndarray, *, tol: float, wall_time: float,
                     max_time: float | None) -> dict | None:
        """The core's rest search from ``guess`` with time held at ``t0`` (its result dict, ``y`` in PhosKinTime's
        state order or None when not accepted), or None: roadrunner. A state the core accepts only by its rounding
        floor, above PhosKinTime's max |dy/dt| <= ``tol``, is left to roadrunner. ``max_time``: the run's limit on
        simulated time, the core's ``max_simulated_time`` (status "max_time")."""
        if not self._usable(constants, "steady_state"):
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        try:
            res = self.model.steady_state(float(t0), self._full(guess), constants=constants, tol=float(tol),
                                          wall_time=float(wall_time),
                                          **({} if max_time is None else {"max_simulated_time": float(max_time)}))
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

    def rest_report(self, constants: dict, t: float, y: np.ndarray, start) -> dict | None:
        """``Model.rest_report`` at (t, y) of the run started at ``start``, or None: roadrunner (also for delay
        chains: the core's report counts their stages as states, roadrunner's holds them)."""
        if self.model is not None and self.stages:
            self._fallback("rest report of a model with delay chains, whose stages roadrunner's report holds fixed",
                           "steady_state")
            return None
        if not self._usable(constants, "steady_state"):
            return None
        from phoskintime_core._core import CoreError, InputError, InvalidError, UnsupportedError

        try:
            out = self.model.rest_report(float(t), y, constants=constants, **self._start_of(start))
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
        if selections is not None and self.stages:
            selections = list(selections) + self.stages
        if selections is not None:  # an id the core does not select: seen here, before the solve
            try:
                self.model.values(float(t[0]), y0, list(selections), constants=constants)
            except (UnsupportedError, InvalidError, InputError) as exc:
                self._fallback(f"the core refuses the call: {exc}")
                return None
        kw = dict(constants=constants, y0=y0, t0=float(t[0]), selections=selections, y0_mode=self.y0_mode,
                  rtol=float(rtol), atol=float(atol), method=METHOD, max_steps=int(max_steps))
        try:
            try:
                out = self.model.simulate(t, outputs=OUTPUTS, **kw)
            except UnsupportedError as exc:
                if OUTPUTS == "stop" or "OutputMode::Step" not in str(exc):
                    raise
                out = self.model.simulate(t, outputs="stop", **kw)
        except (UnsupportedError, InvalidError) as exc:
            self._fallback(f"the core refuses the call: {exc}")
            return None
        except CoreError as exc:
            raise RuntimeError(f"phoskintime-core: {exc}") from exc
        self._count("simulation")
        out = np.asarray(out, dtype=float)
        if self.stages:  # without selections the stages follow the System's states, else the selected ids
            self.final_stages = dict(zip(self.stages, out[-1, -len(self.stages):]))
        return out[:, :self._n if width is None else width]
