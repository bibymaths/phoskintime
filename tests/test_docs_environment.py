"""The docs environment has every package the tutorial builder imports (tools/build_tutorials.py runs in it:
`pixi run -e docs docs-build`, also in .github/workflows/deploy-docs.yml).

A static check: the tests run in the dev environment, which cannot import the docs environment's packages. Every
third-party module the builder imports must be a dependency of the default environment or of the docs feature.
"""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = {"common", "networkmodel", "config", "config_loader", "processing", "networkpruning"}
DIST = {"nbconvert": "nbconvert-core"}  # import name -> package (nbconvert-core: nbconvert without pandoc)


def _imports(path: Path) -> set:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return {m for m in out if m not in sys.stdlib_module_names and m not in OWN and m != "__future__"}


def _docs_environment_packages() -> set:
    m = tomllib.loads((ROOT / "pixi.toml").read_text())
    names = set(m.get("dependencies", {}))
    docs = m.get("feature", {}).get("docs", {})
    names |= set(docs.get("dependencies", {})) | set(docs.get("pypi-dependencies", {}))
    return {re.sub(r"[-_.]+", "-", n.lower()) for n in names}


def test_the_tutorial_builder_imports_only_packages_of_the_docs_environment():
    declared = _docs_environment_packages()
    missing = sorted(m for m in _imports(ROOT / "tools" / "build_tutorials.py") if DIST.get(m, m).lower() not in declared)
    assert missing == []


def test_the_notebook_tools_have_lower_bounds_the_shared_solve_group_can_meet():
    """docs, dev and full share the solve group "default", and dev pins nbformat==5.10.4 and nbclient==0.6.8, so the
    docs feature's lower bounds are those versions (5.11.1 / 0.11.0 cannot be solved together with dev)."""
    m = tomllib.loads((ROOT / "pixi.toml").read_text())
    docs, dev = m["feature"]["docs"]["dependencies"], m["feature"]["dev"]["dependencies"]
    assert docs["nbformat"] == ">=" + dev["nbformat"].lstrip("=")
    assert docs["nbclient"] == ">=" + dev["nbclient"].lstrip("=")
    assert docs["nbconvert-core"].startswith(">=7.17.1")
