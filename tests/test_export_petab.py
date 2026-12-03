"""VAL (final phase): the SBML reaction plan for every model family against the JAX right-hand side, the PEtab
observable encodings, and the PEtab export end to end (gated by PHOSKINTIME_E2E=1). AMICI/pyPESTO run only in the
separate environment (validation/petab/compare_amici.py), never here."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import phoskintime.networkmodel.exchange.sbml as ex



class Kin:
    grid = np.array([0.0, 1.0, 4.0, 10.0])
    Kmat = np.array([[1.0, 2.0, 2.5, 1.2], [1.0, 1.5, 3.0, 0.8]])


class Sys:
    """EGFR (sites T_693, Y_1172) and MAPK1 (site T_185); kinases EGFR, MAPK1; state layout of ``model``."""

    def __init__(self, model: int, seed: int = 0):
        sites = [["T_693", "Y_1172"], ["T_185"]]
        n_states = [(1 << len(s)) if model == 2 else 1 + len(s) for s in sites]
        offset_y = np.array([0, 1 + n_states[0]])
        self.idx = SimpleNamespace(proteins=["EGFR", "MAPK1"], kinases=["EGFR", "MAPK1"], sites=sites, N=2,
                                   total_sites=3, state_dim=int(offset_y[-1] + 1 + n_states[1]), offset_y=offset_y,
                                   offset_s=np.array([0, 2]), n_sites=np.array([2, 1], dtype=np.int32),
                                   n_states=np.array(n_states, dtype=np.int32), p2i={"EGFR": 0, "MAPK1": 1},
                                   k2i={"EGFR": 0, "MAPK1": 1}, proxy_map={})
        self.kin = Kin()
        self.W_global = csr_matrix([[.5, .15], [.4, 0], [.3, 0]])
        self.tf_mat = csr_matrix([[0, .4], [-.2, 0]])  # a repressing edge too
        self.tf_deg = np.array([.4, .2])
        rng = np.random.default_rng(seed)
        self._y0 = rng.uniform(0.2, 1.5, size=self.idx.state_dim)
        self.p = dict(A_i=np.array([.0235, .4]), B_i=np.array([.02, .5]), C_i=np.array([.1, .7]),
                      D_i=np.array([.014, .12]), E_i=np.array([.56, .7]), Dp_i=np.array([.12, .01, .04]),
                      c_k=np.array([.06, .5]), tf_scale=1.377)

    def y0(self):
        return self._y0


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_written_sbml_equals_the_reaction_plan(model):
    """The SBML model written from the plan (sbmlutils) has the plan's right-hand side in roadrunner (the plan's
    equality with the former JAX right-hand side: tests/standards/test_sbml_gate1.py, recorded reference)."""
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    assert len(plan.state_map) == s.idx.state_dim and len(set(plan.state_map)) == s.idx.state_dim
    v = ex.verify_rhs(plan, s)
    assert v["max_abs_rhs_error"] < 1e-12


def test_family_specific_structure():
    comb = ex.make_plan(Sys(2), Sys(2).p, model_code=2)
    assert {"M_EGFR_0", "M_EGFR_3", "M_MAPK1_1"} <= set(comb.species)
    assert "P_EGFR" not in comb.species
    seq = ex.make_plan(Sys(1), Sys(1).p, model_code=1)
    steps = {r.name: r for r in seq.reactions if r.name.startswith("phosphorylation EGFR")}
    assert steps["phosphorylation EGFR_Y_1172"].reactants == ("X_EGFR_T_693",)  # residue order: a chain
    sat = ex.make_plan(Sys(4), Sys(4).p, model_code=4)
    assert any("/ (1 + P_EGFR)" in r.formula for r in sat.reactions if r.name.startswith("phosphorylation"))
    with pytest.raises(ValueError):
        ex.make_plan(Sys(0), Sys(0).p, model_code=3)


@pytest.mark.parametrize("model,site,expected", [(0, 1, ["X_EGFR_Y_1172"]), (4, 0, ["X_EGFR_T_693"]),
                                                 (1, 0, ["X_EGFR_T_693", "X_EGFR_Y_1172"]),
                                                 (1, 1, ["X_EGFR_Y_1172"]), (2, 0, ["M_EGFR_1", "M_EGFR_3"]),
                                                 (2, 1, ["M_EGFR_2", "M_EGFR_3"])])
def test_phospho_occupancy_observable(model, site, expected):
    """The occupancy observable sums the right states, floored like PhosKinTime's fold change
    (max(numerator, FC_FLOOR) / max(base, FC_FLOOR); owner decision 2026-12-02)."""
    import re

    from phoskintime.networkmodel.exchange.petab import num, series_formula

    floor = num(1e-12)

    def terms(formula):
        m = re.fullmatch(rf"max\(\((.+)\), {re.escape(floor)}\) / (\S+)", formula)
        assert m, formula
        return m.group(1).split(" + ")

    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    oid, formula = series_formula(plan, s.idx, s.y0(), "phospho", 0, site)
    assert terms(formula) == expected and oid.startswith("obs_phospho_EGFR")
    pid, pform = series_formula(plan, s.idx, s.y0(), "protein", 0, -1)
    assert len(terms(pform)) == ((4 if model == 2 else 3))
    assert series_formula(plan, s.idx, s.y0(), "mrna", 1, -1)[1] == f"max(R_MAPK1, {floor}) / max(R4_MAPK1, {floor})"


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_petab_export_end_to_end(tmp_path):
    """The synthetic network's run exports as a PEtab problem whose observable formulas reproduce PhosKinTime's
    predictions at θ̂ (the exporter's self-check raises otherwise)."""
    import pandas as pd

    from phoskintime.networkmodel.exchange.petab import export
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    ref = export(out, tmp_path / "petab")
    assert ref["observable_self_check_max_rel"] <= 1e-10 and ref["rhs_check"]["max_abs_rhs_error"] < 1e-8
    for f in ("model.xml", "observables.tsv", "measurements.tsv", "conditions.tsv", "parameters.tsv", "problem.yaml",
              "phoskintime_reference.tsv"):
        assert (tmp_path / "petab" / f).is_file()
    meas = pd.read_csv(tmp_path / "petab" / "measurements.tsv", sep="\t")
    assert len(meas) == ref["n_measurements"] and not ((meas["time"] == 0.0) & (meas["measurement"] == 1.0)).any()


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_petab_export_of_a_data_drive_run(tmp_path):
    """tf_orphan_policy "data_drive" (N31) exports: the driven TF's activity is a TFD_<TF> PCHIP input of the SBML
    model, its observations are not measurements (they are the drive's knots, removed from the fit's loss), the
    observables reproduce PhosKinTime's predictions at θ̂, and sbmlsim's log-likelihood of the problem equals
    -(PhosKinTime's data term + the PEtab constant)."""
    import json

    import pandas as pd
    from sbmlsim.fit.petab_v2.conversion import convert_v1
    from sbmlsim.fit.petab_v2.likelihood import log_likelihood

    from phoskintime.networkmodel.exchange.petab import export
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run", flags=["--tf-orphan-policy", "data_drive"])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    driven = sorted(json.loads((out / "metadata.json").read_text())["regulators"]["data_driven"])
    assert driven, "the synthetic network has no data-driven TF"
    ref = export(out, tmp_path / "petab")
    assert ref["observable_self_check_max_rel"] <= 1e-10 and ref["rhs_check"]["max_abs_rhs_error"] < 1e-8
    model = (tmp_path / "petab" / "model.xml").read_text()
    for tf in driven:
        assert f'id="TFD_{tf}"' in model
    obs = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t")
    meas = pd.read_csv(tmp_path / "petab" / "measurements.tsv", sep="\t")
    measured = set(meas["observableId"])
    for tf in driven:
        own = [o for o in obs["observableId"] if o.split("__")[-1].split("_")[1:2] == [tf] or o.endswith(f"_{tf}")]
        assert not measured.intersection(own), (tf, sorted(measured.intersection(own)))

    convert_v1(tmp_path / "petab" / "problem.yaml", tmp_path / "petab_v2")
    par = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    values = {r.parameterId: float(r.nominalValue) for r in par.itertuples() if int(r.estimate) == 1}
    llh = log_likelihood(tmp_path / "petab_v2" / "problem.yaml", values)
    expected = ref["data_term"] + ref["constant_offset"]
    assert abs(-llh - expected) <= 1e-7 * max(1.0, abs(expected)), (llh, expected)
