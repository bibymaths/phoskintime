from __future__ import annotations

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

# Paths are anchored to the repository root so the test does not depend on the
# working directory or on the checkout folder's name.
REPO_ROOT = Path(__file__).resolve().parents[1]

NOTEBOOKS = [
    REPO_ROOT / "notebooks/11_networkmodel_building_blocks.ipynb",  # fast (dummy data); the tutorials 00-10
    # run fits and are executed by the docs build (tools/build_tutorials.py) and `pixi run -e dev test-notebooks`.
]


@pytest.mark.skip(reason="notebook rewrite pending (owner decision PHASE_FINAL_ADD5: the notebooks start from model "
                         "creation; notebook 11 shows the JAX building blocks removed in v0.7.0)")
@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_educational_notebooks_execute(notebook_path: Path):
    """Execute each educational workflow notebook from top to bottom."""
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(REPO_ROOT)}})
    client.execute()
