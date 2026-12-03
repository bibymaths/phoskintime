"""R5 (PHASE_FINAL_ADD4): the CellML export of the SBML model of every model family (0/1/2/4), converted by
sbml2cellml and validated by libcellml (Validator + Analyser), on the synthetic network of test_export_petab.

Every construct of the SBML model converts (the PCHIP drive as piecewise, the boundary species K, the assignment
rules; the model has no events). libcellml reports no error. Its warnings are of two documented kinds only:
- a TF that is also a kinase enters TFinput with its activity on a 1-min time scale, Kt·tf_activity_time
  (KNOWN_ISSUES V33): per_min × min, dimensionless, which libcellml reports as "not equivalent" with a multiplier of
  10^(~1e-15), a floating-point rounding of 1 (the same unit-definition artifact as the next item; V38);
- the rate variables of the reactions are in ``dimensionless_per_min`` (sbml2cellml's extent per time of the
  dimensionless substance unit) while their formulas are in ``per_min``: the same unit (both 1/min), which
  libcellml's Analyser still reports as "not equivalent" because the two unit definitions are built differently.
"""
import pytest

pytest.importorskip("sbml2cellml")
pytest.importorskip("libcellml")

import phoskintime.networkmodel.exchange.sbml as ex  # noqa: E402
from phoskintime.networkmodel.exchange.cellml import write_cellml  # noqa: E402
from phoskintime.networkmodel.exchange.sbml_model import write_sbml  # noqa: E402
from tests.test_export_petab import Sys  # noqa: E402


def _known_warning(text: str) -> bool:
    import re

    m = re.search(r"\(i\.e\. '10\^([-+0-9.eE]+)'\)", text)
    v33 = ("TFinput_" in text and "'dimensionless' while" in text and "'min x per_min'" in text
           and m is not None and abs(float(m.group(1))) < 1e-12)
    rate_units = "is in 'dimensionless_per_min'" in text and "in 'per_min'" in text and text.split("'")[1].startswith("rx_")
    return v33 or rate_units


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_cellml_of_every_family_is_valid(model, tmp_path):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    sbml = write_sbml(plan, s, tmp_path / "model.xml")
    assert sbml["errors"] == 0
    res = write_cellml(tmp_path / "model.xml", tmp_path / "model.cellml")
    assert res["errors"] == []
    assert res["unconverted"] == []
    unexplained = [w for w in res["warnings"] if not _known_warning(w)]
    assert unexplained == []
    assert sum("TFinput_" in w for w in res["warnings"]) == 2  # EGFR and MAPK1 are TFs and kinases here (V33, V38)
    text = (tmp_path / "model.cellml").read_text()
    assert "<piecewise>" in text  # the PCHIP kinase drive converted, not dropped
    for sid in plan.state_map:
        assert f'name="{sid}"' in text
    assert (tmp_path / "model.rdf").is_file()  # names, SBO terms, annotations, history
    assert res["tool"]["sbml2cellml"] and res["tool"]["libcellml"]


def test_cli_exit_code(tmp_path, capsys):
    from phoskintime.networkmodel.exchange.cellml import main

    s = Sys(0)
    write_sbml(ex.make_plan(s, s.p, model_code=0), s, tmp_path / "m.xml")
    assert main([str(tmp_path / "m.xml"), str(tmp_path / "m.cellml")]) == 0
    assert main([]) == 2
