"""Gate 1 (owner decision PHASE_FINAL_ADD4): the SBML model written with sbmlutils (networkmodel.exchange.sbml_model)
is the same model as PhosKinTime's JAX right-hand side, for the families 0 (distributive), 1 (sequential),
2 (combinatorial, fully expanded) and 4 (saturation).

1. Validation: libsbml consistency checks with every category (units included): no errors; the only warnings are the
   unit warnings of KNOWN_ISSUES V33 (a TF that is also a kinase enters the TF input with c_k * K in 1/min).
2. Right-hand side: roadrunner's rates of change equal the JAX right-hand side at 1000 random states, parameter
   vectors and times per family (relative to the flux scale <= 1e-12).
3. Trajectories at rtol 1e-10 / atol 1e-12 in roadrunner and in sbmlsim against JAX solved at rtol 1e-13 / atol 1e-15
   (so that JAX's own integration error does not dominate): every state on a dense grid and at every PCHIP knot within
   2e-8 relative (the two SBML simulators differ by up to ~1e-8 from each other at these tolerances).
"""
import numpy as np
import pytest

from tests.test_export_petab import Sys

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
roadrunner = pytest.importorskip("roadrunner")

import jax.numpy as jnp  # noqa: E402

import networkmodel.exchange.sbml as ex  # noqa: E402
from networkmodel.backend import make_networkmodel_rhs  # noqa: E402
from networkmodel.exchange import sbml_model as sm  # noqa: E402

FAMILIES = [0, 1, 2, 4]
NAMES = {"A_i": "A", "B_i": "B", "C_i": "C", "D_i": "D", "E_i": "E"}


def _model(tmp_path, family):
    s = Sys(family)
    plan = ex.make_plan(s, s.p, model_code=family)
    path = tmp_path / f"m{family}.xml"
    res = sm.write_sbml(plan, s, path)
    return s, plan, path, res


@pytest.mark.parametrize("family", FAMILIES)
def test_the_sbml_model_validates(tmp_path, family):
    _s, _plan, _path, res = _model(tmp_path, family)
    assert res["errors"] == 0, res["messages"]
    others = [m for m in res["messages"] if not (m[1] == 10513 and "TFinput_" in m[2])]
    assert others == [], others


def _set_parameters(rr, s, p):
    for k, short in NAMES.items():
        for i, g in enumerate(s.idx.proteins):
            rr.model[ex.sid(short, g)] = float(p[k][i])
    for i, g in enumerate(s.idx.proteins):
        for j, site in enumerate(s.idx.sites[i]):
            rr.model[ex.sid("Dp", g, site)] = float(p["Dp_i"][s.idx.offset_s[i] + j])
    for k, kinase in enumerate(s.idx.kinases):
        rr.model[ex.sid("ck", kinase)] = float(p["c_k"][k])
    rr.model["tf_scale"] = float(p["tf_scale"])


@pytest.mark.parametrize("family", FAMILIES)
def test_the_right_hand_side_equals_the_jax_rhs(tmp_path, family):
    s, plan, path, _ = _model(tmp_path, family)
    rr = roadrunner.RoadRunner(str(path))
    fl = list(rr.model.getFloatingSpeciesIds())
    order = [fl.index(sp) for sp in plan.state_map]
    rhs = jax.jit(make_networkmodel_rhs(s, model_id=family))
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(1000):
        p = {k: np.asarray(v, float) * np.exp(rng.uniform(-1.5, 1.5, np.shape(v))) for k, v in s.p.items()}
        y = rng.uniform(0.05, 3.0, s.idx.state_dim)
        t = float(rng.uniform(-1.0, 14.0))
        _set_parameters(rr, s, p)
        rr.model.setTime(t)
        state = np.empty(len(fl))
        state[order] = y
        rr.model.setFloatingSpeciesAmounts(state)
        na = rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        rates = np.asarray(na).ravel()[[cols.index(sp) for sp in plan.state_map]]
        ref = np.asarray(rhs(jnp.asarray(t), jnp.asarray(y), {k: jnp.asarray(v) for k, v in p.items()}))
        worst = max(worst, float(np.max(np.abs(rates - ref)) / np.max(np.abs(ref))))
    assert worst <= 1e-12, worst


@pytest.mark.parametrize("family", FAMILIES)
def test_trajectories_in_roadrunner_and_sbmlsim_equal_jax(tmp_path, family):
    diffrax = pytest.importorskip("diffrax")
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator.simulator import Simulator

    s, plan, path, _ = _model(tmp_path, family)
    knots = np.asarray(s.kin.grid, float)
    ts = np.unique(np.concatenate([np.linspace(0.0, 14.0, 141), knots]))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(make_networkmodel_rhs(s, model_id=family)), diffrax.Kvaerno5(), t0=0.0, t1=float(ts[-1]),
        dt0=1e-3, y0=jnp.asarray(s.y0(), dtype=jnp.float64), args={k: jnp.asarray(v) for k, v in s.p.items()},
        saveat=diffrax.SaveAt(ts=jnp.asarray(ts)), max_steps=10 ** 7,
        stepsize_controller=diffrax.PIDController(rtol=1e-13, atol=1e-15, jump_ts=jnp.asarray(knots)))
    A = np.asarray(sol.ys)

    rr = roadrunner.RoadRunner(str(path))
    rr.integrator.relative_tolerance = 1e-10
    rr.integrator.absolute_tolerance = 1e-12
    rr.timeCourseSelections = ["time"] + list(plan.state_map)
    R = np.asarray(rr.simulate(times=list(ts)))[:, 1:]

    sim = Simulator(n_workers=1, relative_tolerance=1e-10, absolute_tolerance=1e-12)
    res = sim.run(sim.load(path), Simulation(end=float(ts[-1]), times=[float(t) for t in ts]))
    ds = res.to_xarray() if hasattr(res, "to_xarray") else res
    names = list(getattr(ds, "data_vars", {}))
    S = np.stack([np.asarray(ds[f"[{sp}]" if f"[{sp}]" in names else sp]).reshape(-1) for sp in plan.state_map], 1)

    def rel(X, Y):
        return float(np.max(np.abs(X - Y) / np.maximum(np.abs(Y), 1e-12)))

    kn = np.isin(ts, knots)
    assert rel(R, A) <= 2e-8 and rel(S, A) <= 2e-8, (rel(R, A), rel(S, A))
    assert rel(R[kn], A[kn]) <= 2e-8 and rel(S[kn], A[kn]) <= 2e-8


def test_r2_annotations_history_and_provenance(tmp_path):
    """R2: every species and reaction is annotated with identifiers.org resources that pass pymetadata's registry
    validation; the model has taxon NCBI 9606, a model history with a creator and timestamps, the creators' ORCID and
    the provenance (licence, PhosKinTime version and commit, tool versions) in its notes."""
    import libsbml
    from pymetadata.core.annotation import RDFAnnotation
    from pymetadata.core.miriam import BQB

    s = Sys(2)
    plan = ex.make_plan(s, s.p, model_code=2)
    path = tmp_path / "m.xml"
    res = sm.write_sbml(plan, s, path, uniprot={"EGFR": "P00533", "MAPK1": "P28482"})
    assert res["errors"] == 0
    m = libsbml.readSBMLFromFile(str(path)).getModel()
    assert all(m.getSpecies(i).isSetAnnotation() for i in range(m.getNumSpecies()))
    assert all(m.getReaction(i).isSetAnnotation() for i in range(m.getNumReactions()))
    text = path.read_text()
    assert "identifiers.org/taxonomy:9606" in text and "identifiers.org/uniprot:P00533" in text
    assert m.isSetModelHistory() and m.getModelHistory().getNumCreators() >= 1
    notes = m.getNotesString()
    assert "ORCID 0009-0005-3179-7408" in notes and "Licence of this model file" in notes
    assert "sbmlutils" in notes and "pymetadata" in notes and "Generated by PhosKinTime" in notes
    resources = sorted(set(__import__("re").findall(r'identifiers\.org/([^"]+)"', text)))
    assert resources
    invalid = [r for r in resources if not RDFAnnotation(qualifier=BQB.IS, resource=r).validate()]
    assert invalid == [], invalid
