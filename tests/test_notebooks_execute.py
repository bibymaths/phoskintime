"""The tutorial notebooks that build no fit execute from top to bottom (00-06: overview, model creation, inputs,
validation, network, parameters, objective; each builds the example problem in a few seconds). The tutorials 07-11 run
fits and are executed by the docs build (tools/build_tutorials.py) and `pixi run -e dev test-notebooks`."""
from __future__ import annotations

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

# Paths are anchored to the repository root so the test does not depend on the
# working directory or on the checkout folder's name.
REPO_ROOT = Path(__file__).resolve().parents[1]

NOTEBOOKS = sorted(p for p in (REPO_ROOT / "notebooks").glob("0[0-6]_*.ipynb"))


def test_the_fast_tutorials_are_listed():
    assert [p.name[:2] for p in NOTEBOOKS] == ["00", "01", "02", "03", "04", "05", "06"]


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_educational_notebooks_execute(notebook_path: Path):
    """Execute each educational workflow notebook from top to bottom."""
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(REPO_ROOT)}})
    client.execute()
