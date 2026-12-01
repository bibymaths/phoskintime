"""A5: pyproject.toml declares the dependencies the shipped packages import, so a wheel installs into a clean venv."""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ["networkmodel", "networkpruning", "common", "config", "processing", "config_loader.py"]
OWN = {"networkmodel", "networkpruning", "common", "config", "processing", "config_loader", "experimental"}  # experimental: lazy, not shipped
DIST = {"SALib": "salib", "libsbml": "python-libsbml", "yaml": "pyyaml"}  # import name -> distribution
EXTRA = {"openpyxl", "xlsxwriter", "tabulate", "jinja2"}  # read by pandas (Excel, markdown, LaTeX), not imported by name


def _declared():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"].get("dependencies", [])
    return {re.split(r"[<>=!~\[ ;]", d, maxsplit=1)[0].lower().replace("_", "-") for d in deps}


def _imported():
    out = set()
    for name in SHIPPED:
        p = ROOT / name
        for f in ([p] if p.suffix else p.rglob("*.py")):
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Import):
                    out |= {a.name.split(".")[0] for a in n.names}
                elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                    out.add(n.module.split(".")[0])
    return {m for m in out if m not in sys.stdlib_module_names and m not in OWN}


def test_every_third_party_import_is_a_declared_dependency():
    declared = _declared()
    missing = sorted(m for m in _imported() if DIST.get(m, m).lower() not in declared)
    assert missing == []


def test_the_pandas_backends_are_declared():
    assert EXTRA <= _declared()


def test_every_dependency_has_a_bounded_range():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert deps and all(re.search(r"[<>=~]", d) for d in deps)
