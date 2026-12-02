"""Simulation of a System through its SBML model in libroadrunner (owner decisions PHASE_FINAL_ADD4/ADD6: the
trajectories of every output come from the SBML model the fit uses, not from the JAX right-hand side).

The System's reaction plan (``networkmodel.exchange.sbml.make_plan``) is written once per System with sbmlutils
(``networkmodel.exchange.sbml_model``, Gate 1) and loaded into roadrunner; every call sets the System's current
parameters (c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale; the derived quantities are assignment rules) and initial
state, and integrates with CVODE.

Entry points: ``simulate`` (trajectory at given times, PhosKinTime's state order) and ``rates`` (dy/dt at (t, y)).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

PARAM_KEYS = ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale")
_SHORT = {"A_i": "A", "B_i": "B", "C_i": "C", "D_i": "D", "E_i": "E"}


def _parameters(sys) -> dict:
    """The System's current parameters as the plan's dict."""
    out = {k: np.asarray(getattr(sys, k), dtype=float) for k in PARAM_KEYS if k != "tf_scale"}
    out["tf_scale"] = float(np.asarray(sys.tf_scale, dtype=float).reshape(-1)[0])
    for lam in ("lambda_kin", "lambda_tf"):  # fitted weight smoothing: λ is an SBML parameter (make_plan)
        if getattr(sys, "smoothing_targets", None) is not None and getattr(sys, f"fitted_{lam}", None) is not None:
            out[lam] = float(getattr(sys, f"fitted_{lam}"))
    return out


class SbmlModel:
    """The SBML model of a System in roadrunner, with the System's parameter ids (see the module docstring)."""

    def __init__(self, sys, model_code: int):
        import roadrunner

        from networkmodel.exchange import sbml as ex
        from networkmodel.exchange import sbml_model as sm

        self.model_code = int(model_code)
        plan = ex.make_plan(sys, _parameters(sys), model_code=self.model_code)
        tmp = Path(tempfile.mkdtemp(prefix="phoskintime_sbml_"))
        try:
            res = sm.write_sbml(plan, sys, tmp / "model.xml")
            if res["errors"]:
                raise RuntimeError(f"the SBML model of the System has {res['errors']} errors: {res['messages']}")
            self.sbml = (tmp / "model.xml").read_text(encoding="utf-8")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.rr = roadrunner.RoadRunner(self.sbml)
        self.state_map = list(plan.state_map)
        self._lambdas = {lam for lam in ("lambda_kin", "lambda_tf") if lam in plan.parameters}
        fl = list(self.rr.model.getFloatingSpeciesIds())
        self._order = np.array([fl.index(s) for s in self.state_map], dtype=int)
        self._n_floating = len(fl)
        idx = sys.idx
        self._ids = {k: [ex.sid(s, g) for g in idx.proteins] for k, s in _SHORT.items()}
        self._ids["Dp_i"] = [ex.sid("Dp", g, site) for i, g in enumerate(idx.proteins) for site in idx.sites[i]]
        self._ids["c_k"] = [ex.sid("ck", k) for k in idx.kinases]

    def set_parameters(self, sys) -> None:
        """Set the System's current parameters."""
        p = _parameters(sys)
        m = self.rr.model
        for key, ids in self._ids.items():
            for sid_, v in zip(ids, np.asarray(p[key], float).reshape(-1)):
                m[sid_] = float(v)
        m["tf_scale"] = p["tf_scale"]
        for lam in ("lambda_kin", "lambda_tf"):
            if lam in p and lam in self._lambdas:
                m[lam] = p[lam]

    def _set_state(self, y) -> None:
        state = np.empty(self._n_floating)
        state[self._order] = np.asarray(y, dtype=float)
        self.rr.model.setFloatingSpeciesAmounts(state)

    def simulate(self, sys, t_eval, *, rtol: float, atol: float, max_steps: int) -> np.ndarray:
        """Trajectory from ``sys.y0()`` at ``t_eval`` (first time = start), rows in ``t_eval`` order, columns in
        PhosKinTime's state order."""
        t = np.asarray(t_eval, dtype=float)
        rr = self.rr
        rr.reset()
        self.set_parameters(sys)
        integ = rr.integrator
        integ.relative_tolerance = float(rtol)
        integ.absolute_tolerance = float(atol)
        integ.maximum_num_steps = int(max_steps)
        rr.model.setTime(float(t[0]))
        self._set_state(sys.y0())
        if t.size == 1:
            return np.asarray(sys.y0(), dtype=float)[None, :]
        rr.timeCourseSelections = ["time"] + self.state_map
        out = np.asarray(rr.simulate(times=[float(x) for x in t]), dtype=float)
        return out[:, 1:]

    def rates(self, sys, t: float, y) -> np.ndarray:
        """dy/dt at (t, y) with the System's current parameters, in PhosKinTime's state order."""
        self.set_parameters(sys)
        self.rr.model.setTime(float(t))
        self._set_state(y)
        na = self.rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        vals = np.asarray(na, dtype=float).ravel()
        return vals[[cols.index(s) for s in self.state_map]]


def model_of(sys) -> SbmlModel:
    """The System's SbmlModel (built once and kept on the System)."""
    from networkmodel.config import MODEL

    m = getattr(sys, "_sbml_model", None)
    if m is None:
        m = SbmlModel(sys, int(MODEL))
        sys._sbml_model = m
    return m


def simulate(sys, t_eval, *, rtol: float, atol: float, max_steps: int) -> np.ndarray:
    """Trajectory of the System's SBML model from ``sys.y0()`` at ``t_eval`` (see ``SbmlModel.simulate``)."""
    return model_of(sys).simulate(sys, t_eval, rtol=rtol, atol=atol, max_steps=max_steps)


def rates(sys, t: float, y) -> np.ndarray:
    """dy/dt of the System's SBML model at (t, y) (see ``SbmlModel.rates``)."""
    return model_of(sys).rates(sys, t, y)
