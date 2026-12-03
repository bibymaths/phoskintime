"""A7: the unused dependencies are gone from the pixi manifest (imageio, pydot, python-dotenv, vulture, mkdocs-jupyter,
the viz environment), and the things that were only needed transitively still import."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOVED = ["imageio", "pydot", "python-dotenv", "vulture", "mkdocs-jupyter"]


def _manifest():
    return tomllib.loads((ROOT / "pixi.toml").read_text())


def test_removed_dependencies_are_not_in_the_manifest():
    text = (ROOT / "pixi.toml").read_text()
    for name in REMOVED:
        assert not re.search(rf"^{re.escape(name)}\s*=", text, re.M), name


def test_no_viz_environment():
    m = _manifest()
    assert "viz" not in m["environments"] and "viz" not in m.get("feature", {})
    assert all("viz" not in e.get("features", []) for e in m["environments"].values() if isinstance(e, dict))


def test_lock_has_no_removed_packages():
    lock = (ROOT / "pixi.lock").read_text()
    for name in ("imageio", "pydot", "python-dotenv", "vulture", "mkdocs-jupyter", "optuna-dashboard", "gravis", "pygraphviz"):
        assert not re.search(rf"/{re.escape(name)}-\d", lock), name


def test_yaml_still_imports():
    import yaml  # noqa: F401  (phoskintime/common/results.py)
