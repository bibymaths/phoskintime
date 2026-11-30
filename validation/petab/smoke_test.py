"""Smoke test of the separate PEtab / pyPESTO / AMICI environment (owner DECISIONS_M2 "Dependencies").

Toy model A -> B (rate k1 * A), observable B, synthetic data from k1 = 0.3; AMICI compiles and simulates it,
pyPESTO runs one local fit through the PEtab importer. Writes smoke_test_result.json next to this file.
Run: pixi run --manifest-path validation/petab/pixi.toml smoke
"""
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
out = {"versions": {p: version(p) for p in ("amici", "pypesto", "petab", "python-libsbml", "numpy", "scipy")},
       "python": sys.version.split()[0]}


def toy_sbml(path):
    import libsbml

    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId("toy")
    c = m.createCompartment()
    c.setId("cell"), c.setSize(1.0), c.setConstant(True)
    for sid, x0 in (("A", 1.0), ("B", 0.0)):
        s = m.createSpecies()
        s.setId(sid), s.setCompartment("cell"), s.setInitialConcentration(x0)
        s.setHasOnlySubstanceUnits(False), s.setBoundaryCondition(False), s.setConstant(False)
    p = m.createParameter()
    p.setId("k1"), p.setValue(0.1), p.setConstant(True)
    r = m.createReaction()
    r.setId("r1"), r.setReversible(False), r.setFast(False)
    sr = r.createReactant()
    sr.setSpecies("A"), sr.setStoichiometry(1.0), sr.setConstant(True)
    sp = r.createProduct()
    sp.setSpecies("B"), sp.setStoichiometry(1.0), sp.setConstant(True)
    r.createKineticLaw().setMath(libsbml.parseL3Formula("k1 * A"))
    libsbml.writeSBMLToFile(doc, str(path))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    toy_sbml(tmp / "model.xml")
    t = np.array([0.5, 1, 2, 4, 8, 16.0])
    b = 1.0 - np.exp(-0.3 * t)
    pd.DataFrame({"conditionId": ["c0"]}).to_csv(tmp / "conditions.tsv", sep="\t", index=False)
    pd.DataFrame({"observableId": ["obs_B"], "observableFormula": ["B"], "noiseFormula": ["0.05"]}).to_csv(
        tmp / "observables.tsv", sep="\t", index=False)
    pd.DataFrame({"observableId": "obs_B", "simulationConditionId": "c0", "time": t, "measurement": b}).to_csv(
        tmp / "measurements.tsv", sep="\t", index=False)
    pd.DataFrame({"parameterId": ["k1"], "parameterScale": ["log10"], "lowerBound": [1e-3], "upperBound": [10.0],
                  "nominalValue": [0.1], "estimate": [1]}).to_csv(tmp / "parameters.tsv", sep="\t", index=False)
    import petab.v1 as petab  # PEtab 0.10: the v1 format lives in petab.v1

    problem = petab.Problem.from_files(sbml_file=tmp / "model.xml", condition_file=tmp / "conditions.tsv",
                                       measurement_file=tmp / "measurements.tsv",
                                       parameter_file=tmp / "parameters.tsv", observable_files=tmp / "observables.tsv")
    out["petab_lint_errors"] = bool(petab.lint_problem(problem))

    from amici.importers.petab.v1 import import_petab_problem  # AMICI 1.x layout
    from amici.sim.sundials.petab.v1 import simulate_petab

    model = import_petab_problem(problem, output_dir=str(tmp / "amici_model"), compile_=True)
    sim = simulate_petab(problem, amici_model=model, problem_parameters={"k1": 0.3}, scaled_parameters=False)
    rdata = sim["rdatas"][0]
    out["amici_status"] = int(rdata.status)
    out["amici_max_abs_err_vs_analytic"] = float(np.max(np.abs(np.asarray(rdata.y)[:, 0] - b)))
    out["amici_llh_at_truth"] = float(sim["llh"])

    import pypesto.optimize
    import pypesto.petab

    importer = pypesto.petab.PetabImporter(problem, output_folder=str(tmp / "pypesto"))
    pp = importer.create_problem()
    res = pypesto.optimize.minimize(pp, n_starts=1, optimizer=pypesto.optimize.ScipyOptimizer(),
                                    progress_bar=False)
    best = res.optimize_result.list[0]
    out["pypesto_fval"] = float(best.fval)
    out["pypesto_k1"] = float(10 ** np.asarray(best.x)[0])

ok = (not out["petab_lint_errors"] and out["amici_status"] == 0 and out["amici_max_abs_err_vs_analytic"] < 1e-5
      and abs(out["pypesto_k1"] - 0.3) < 1e-3)
out["ok"] = bool(ok)
(HERE / "smoke_test_result.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
