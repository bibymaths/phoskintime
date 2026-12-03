"""R2/R6 (PHASE_FINAL_ADD4): the COMBINE archive (pymetadata), the sbmlsim experiments and global sensitivity, and the
``export standards`` command, on the synthetic networks of every model family; the command on a finished run end to
end (gated by PHOSKINTIME_E2E=1)."""
import json
import os
import zipfile

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import combine as cb
from phoskintime.networkmodel.exchange import experiments as E
from phoskintime.networkmodel.exchange import sbml_model as sm
from phoskintime.networkmodel.exchange.standards import kinetic_parameters, write_bundle
from tests.test_export_petab import Sys

TIMES = [0.0, 5.0, 15.0, 30.0, 60.0, 120.0]


def _sbml(tmp_path, model=0):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    xml = tmp_path / f"m{model}.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    return s, plan, xml


def test_every_annotation_is_valid_in_the_identifiers_registry(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    rep = cb.annotation_report(xml)
    assert rep["n"] > 0 and rep["valid"] == rep["n"] and not rep["invalid"]
    assert {"go", "taxonomy"} <= set(rep["collections"])


def test_an_archive_is_written_and_read_back(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    (tmp_path / "README.md").write_text("# x\n")
    omex = cb.write_omex(tmp_path / "a.omex", [cb.Entry(xml, "./model.xml", master=True),
                                               cb.Entry(tmp_path / "README.md", "./README.md")])
    res = cb.validate_omex(omex)
    assert not res["errors"] and res["sbml"]["./model.xml"]["errors"] == 0
    with zipfile.ZipFile(omex) as zf:
        assert "manifest.xml" in zf.namelist()
    with pytest.raises(ValueError):
        cb.write_omex(tmp_path / "b.omex", [cb.Entry(tmp_path / "README.md", "./README.md", master=True)])


def test_a_file_outside_the_manifest_is_an_error(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    omex = cb.write_omex(tmp_path / "a.omex", [cb.Entry(xml, "./model.xml", master=True)])
    with zipfile.ZipFile(omex, "a") as zf:
        zf.writestr("extra.txt", "not listed")
    assert any("not in the manifest" in e for e in cb.validate_omex(omex)["errors"])


def test_experiments_round_trip_through_json_and_match_roadrunner(tmp_path):
    import roadrunner

    _s, _plan, xml = _sbml(tmp_path)
    path = E.write_simulation(E.timecourse(TIMES), tmp_path / "tc.json")
    cols, values = E.run_experiment(xml, path)
    rr = roadrunner.RoadRunner(str(xml))
    rr.integrator.relative_tolerance, rr.integrator.absolute_tolerance = 1e-10, 1e-12
    species = E.species_ids(xml)
    ref = np.asarray(rr.simulate(times=TIMES, selections=["time"] + species))
    got = values[:, [cols.index(c) for c in ["time"] + species]]
    assert np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-12)) < 1e-7


def test_design_d5_halves_one_parameter_per_simulation(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    sims = E.d5_simulations(xml, TIMES)
    vals = E.parameter_values(xml)
    expected = {f"d5_{p}" for p in vals if p.startswith(("ck_", "A_"))}
    assert set(sims) == expected
    for key, sim in sims.items():
        (target, value), = dict(sim.preinit_changes).items()
        assert key == f"d5_{target}" and float(getattr(value, "magnitude", value)) == pytest.approx(0.5 * vals[target])
    _c0, base = E.run_experiment(xml, E.write_simulation(E.timecourse(TIMES), tmp_path / "tc.json"))
    _c1, pert = E.run_experiment(xml, E.write_simulation(sims[sorted(sims)[0]], tmp_path / "d5.json"))
    assert not np.allclose(base, pert)


@pytest.mark.parametrize("method,n", [("morris", 4), ("sobol", 8)])
def test_global_sensitivity_gives_indices_per_species_parameter_and_time(tmp_path, method, n):
    _s, _plan, xml = _sbml(tmp_path)
    params = kinetic_parameters(xml)[:4]
    df, design = E.global_sensitivity(xml, params, TIMES, method=method, n=n)
    assert set(df["parameter"]) == set(params) and set(df["observable"]) == set(E.species_ids(xml))
    assert design["method"] == method
    main = df[df["index"] == ("mu_star" if method == "morris" else "ST")]
    assert np.isfinite(main[main["time"] > 0]["value"]).any()


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_the_standards_archive_passes_every_check(tmp_path, model):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    rep = write_bundle(plan, s, tmp_path, times=TIMES, name=f"m{model}", sensitivity="morris", sensitivity_n=4)
    assert rep["ok"], json.dumps(rep["checks"], indent=1, default=str)[:3000]
    assert rep["checks"]["experiments_from_archive"]["max_rel_diff"] <= 1e-12
    locations = {e["location"] for e in rep["checks"]["omex"]["entries"]}
    for loc in ("./model.xml", "./equations.md", "./diagrams/model_pd.sbgn", "./diagrams/model_af.sbgn",
                "./cellml/model.cellml", "./experiments/timecourse.json", "./sensitivity/global_morris.csv",
                "./README.md"):
        assert loc in locations, loc
    assert (tmp_path / f"m{model}_standards_report.json").is_file()


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_export_standards_end_to_end(tmp_path):
    """A finished synthetic run exports as one archive whose checks all pass, including its PEtab v2 problem read
    and simulated by sbmlsim from the extracted archive."""
    from phoskintime.networkmodel.exchange.standards import export
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    rep = export(out, tmp_path / "std", sensitivity="morris", sensitivity_n=4)
    assert rep["ok"], json.dumps(rep["checks"], indent=1, default=str)[:3000]
    assert rep["checks"]["petab_from_archive"]["experiments"] >= 1
