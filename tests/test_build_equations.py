"""R4: the equation pages are generated from each model family's SBML model by sbmlode (tools/build_equations.py)."""
import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("sbmlode")
pytest.importorskip("sbmlutils")

TOOL = Path(__file__).resolve().parents[1] / "tools" / "build_equations.py"


def _tool():
    spec = importlib.util.spec_from_file_location("build_equations", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _odes(text: str) -> set[str]:
    """The ids of the states with a d/dt line, e.g. R_EGFR, X_EGFR\\_T\\_693 (LaTeX underscores unescaped)."""
    found = re.findall(r"\\frac\{\\mathrm\{d\} (\w)_\{\\mathrm\{([^}]*)\}\}\}\{\\mathrm\{d\} t\}", text)
    return {f"{sym}_{sub.replace(chr(92) + '_', '_')}" for sym, sub in found}


def test_every_family_page_has_the_odes_of_its_states(tmp_path):
    tool = _tool()
    assert tool.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "index.md").is_file()
    for code, family in tool.FAMILIES.items():
        page = tmp_path / f"{family}.md"
        assert (tmp_path / f"{family}.xml").is_file()
        text = page.read_text(encoding="utf-8")
        assert text.startswith(f"# {tool.TITLES[code]}")
        odes = _odes(text)
        assert {"R_EGFR", "R_MAPK1"} <= odes, (family, odes)
        if code == 2:  # one form per pattern m = 0 .. 2^n - 1 (EGFR: 2 sites, MAPK1: 1 site)
            assert {"M_EGFR_0", "M_EGFR_1", "M_EGFR_2", "M_EGFR_3", "M_MAPK1_0", "M_MAPK1_1"} <= odes, (family, odes)
        else:
            assert {"P_EGFR", "P_MAPK1", "X_EGFR_T_693", "X_EGFR_Y_1172", "X_MAPK1_T_185"} <= odes, (family, odes)
