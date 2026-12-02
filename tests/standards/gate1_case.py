"""Gate 1 on a finished synthetic run (subprocess of tests/standards/test_sbml_gate1_runs.py).

Rebuilds the run's problem from model_spec/ (networkmodel.problem.load_problem: the System exactly as the run built
it, with its options), writes its SBML with sbmlutils (networkmodel.exchange.sbml_model) at the fitted θ̂, and compares
it with the JAX model the fit uses:

- validation: libsbml all categories (errors; warnings other than KNOWN_ISSUES V33);
- right-hand side: roadrunner's rates of change vs the JAX right-hand side at 300 random states and times at θ̂;
- trajectories in roadrunner (rtol 1e-10 / atol 1e-12) and sbmlsim (rtol 1e-12 / atol 1e-14: at 1e-10 its own
  integration error reached 2.6e-8 from a steady-state start and fell to 4e-10 at 1e-12, so the gap was the integrator,
  not the model) vs JAX at rtol 1e-13 / atol 1e-15, at the data time points (solver grid), a dense grid and every PCHIP
  knot;
- the fold-change observables of the fit (networkmodel.backend.predict_observables) from each trajectory.

Usage: python tests/standards/gate1_case.py <run_dir> <model_code> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


class _WithY0:
    """The run's System with a fixed initial state (the data state, or the rest point at θ̂)."""

    def __init__(self, sys_obj, y0):
        self._s, self._y0 = sys_obj, np.asarray(y0, dtype=float)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def y0(self):
        return self._y0


def main(run_dir: str, model_code: int, out_path: str) -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    import diffrax
    import roadrunner
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator.simulator import Simulator

    import networkmodel.exchange.sbml as ex
    from networkmodel.backend import (_unpack_theta_jax, make_networkmodel_rhs, network_steady_state,
                                      predict_observables)
    from networkmodel.exchange import sbml_model as sm
    from networkmodel.problem import load_problem

    run = Path(run_dir)
    problem = load_problem(run)
    s = problem.sys
    theta = jnp.asarray(problem.theta_hat, dtype=jnp.float64)
    p = {k: np.asarray(v, dtype=float) for k, v in _unpack_theta_jax(theta, problem.slices).items()}
    rhs_raw = make_networkmodel_rhs(s, problem.slices, model_id=model_code)
    y_data = np.asarray(s.data_y0(), dtype=float)
    if getattr(s, "ic_policy", "data") == "steady_state_all":
        y0 = np.asarray(network_steady_state(rhs_raw, theta, jnp.asarray(y_data), t0=float(s.kin.grid[0]),
                                             tol=getattr(s, "steady_state_tol", 1e-8)))
    else:
        y0 = y_data
    proxy = _WithY0(s, y0)
    plan = ex.make_plan(proxy, p, model_code=model_code)
    sbml = run / "gate1_model.xml"
    val = sm.write_sbml(plan, proxy, sbml)
    others = [m for m in val["messages"] if not (m[1] == 10513 and "TFinput_" in m[2])]
    out = {"errors": val["errors"], "other_warnings": [list(m) for m in others], "n_states": int(y0.size),
           "n_reactions": len(plan.reactions)}

    # right-hand side at θ̂ (random states and times)
    rhs = jax.jit(make_networkmodel_rhs(s, model_id=model_code))
    pj = {k: jnp.asarray(v) for k, v in p.items()}
    rr = roadrunner.RoadRunner(str(sbml))
    rng = np.random.default_rng(11)
    fl = list(rr.model.getFloatingSpeciesIds())
    order = [fl.index(sp) for sp in plan.state_map]
    grid = np.asarray(s.kin.grid, dtype=float)
    worst = 0.0
    for _ in range(300):
        y = y0 * np.exp(rng.uniform(-1.0, 1.0, y0.size)) + rng.uniform(0.0, 0.2, y0.size)
        t = float(rng.uniform(grid[0] - 1.0, grid[-1] + 60.0))
        rr.model.setTime(t)
        st = np.empty(len(fl))
        st[order] = y
        rr.model.setFloatingSpeciesAmounts(st)
        na = rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        rates = np.asarray(na).ravel()[[cols.index(sp) for sp in plan.state_map]]
        ref = np.asarray(rhs(jnp.asarray(t), jnp.asarray(y), pj))
        worst = max(worst, float(np.max(np.abs(rates - ref)) / max(float(np.max(np.abs(ref))), 1e-300)))
    out["rhs_max_rel_flux_scale"] = worst

    # trajectories
    solver_t = np.asarray(problem.solver_times, dtype=float)
    ts = np.unique(np.concatenate([solver_t, np.linspace(solver_t[0], solver_t[-1], 401), grid[grid >= solver_t[0]]]))
    sol = diffrax.diffeqsolve(diffrax.ODETerm(rhs), diffrax.Kvaerno5(), t0=float(ts[0]), t1=float(ts[-1]), dt0=1e-3,
                              y0=jnp.asarray(y0), args=pj, saveat=diffrax.SaveAt(ts=jnp.asarray(ts)),
                              stepsize_controller=diffrax.PIDController(rtol=1e-13, atol=1e-15,
                                                                        jump_ts=jnp.asarray(grid)),
                              max_steps=10 ** 7)
    A = np.asarray(sol.ys)
    rr.reset()
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.timeCourseSelections = ["time"] + list(plan.state_map)
    R = np.asarray(rr.simulate(times=list(ts)))[:, 1:]
    simr = Simulator(n_workers=1, relative_tolerance=1e-12, absolute_tolerance=1e-14)
    res = simr.run(simr.load(sbml), Simulation(start=float(ts[0]), end=float(ts[-1]), times=[float(t) for t in ts]))
    ds = res.to_xarray() if hasattr(res, "to_xarray") else res
    names = list(getattr(ds, "data_vars", {}))
    S = np.stack([np.asarray(ds[f"[{sp}]" if f"[{sp}]" in names else sp]).reshape(-1) for sp in plan.state_map], 1)

    def cmp(X, Y):
        """max abs; max elementwise relative; max over columns of max|X - Y| / max|Y| (relative to each species' or
        observable row's own scale, the Gate 1 criterion: elementwise relative errors blow up where a state passes
        close to zero)."""
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if Y.ndim == 1:  # one modality's observables (rows of every series): the modality's scale
            X, Y = X[:, None], Y[:, None]
        d = np.abs(X - Y)
        scale = np.maximum(np.max(np.abs(Y), axis=0), 1e-12)
        return {"max_abs": float(d.max()), "max_rel": float((d / np.maximum(np.abs(Y), 1e-12)).max()),
                "max_rel_scale": float((d.max(axis=0) / scale).max())}

    at_data = np.isin(ts, solver_t)
    at_knots = np.isin(ts, grid)
    for name, X in (("roadrunner", R), ("sbmlsim", S)):
        out[f"traj_{name}_vs_jax"] = cmp(X, A)
        out[f"traj_{name}_vs_jax_at_data"] = cmp(X[at_data], A[at_data])
        if at_knots.any():
            out[f"traj_{name}_vs_jax_at_knots"] = cmp(X[at_knots], A[at_knots])
    out["traj_sbmlsim_vs_roadrunner"] = cmp(S, R)

    # the fit's fold-change observables from each trajectory (at the data time points)
    def obs(Y):
        o = predict_observables(jnp.asarray(Y[at_data]), problem.loss_data, problem.data_mode,
                                networkmodel_layout=True)
        return {k: np.asarray(v[0]) for k, v in o.items() if v is not None}

    oA = obs(A)
    for name, X in (("roadrunner", R), ("sbmlsim", S)):
        oX = obs(X)
        out[f"obs_{name}_vs_jax"] = {k: cmp(oX[k], oA[k]) for k in oA if k in oX}
    Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
