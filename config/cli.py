"""
Command‑line entry point for the phoskintime pipeline.

Usage
--------------
# Run from the repository root through pixi (the `phoskintime` task is
# `python -m config.cli`; see pixi.toml).

# preprocessing
pixi run phoskintime prep

# KinOpt and TFOpt are separate tools (github.com/bibymaths/KinOpt and TFOpt).
# Their result workbooks are inputs here; see the 'External tools' docs page.

# run the integrated Global Model
pixi run phoskintime networkmodel

# remove caches and build artifacts
pixi run phoskintime clean
"""
import os
import shutil
from pathlib import Path
import subprocess as sp
import sys
import typer

# …/phoskintime
ROOT = Path(__file__).resolve().parent.parent
# current venv’s python
PY = sys.executable


def _run(cmd: list[str]) -> None:
    """
    Echo + run from the package root.
    Args:
        cmd: List of command line arguments.
    Returns:
        None
    """
    typer.echo(f"$ {' '.join(cmd)}")
    sp.check_call([PY, "-m", *cmd], cwd=ROOT)


def _python_module(module: str, cfg: Path | None, outdir: Path | None = None) -> list[str]:
    """
    Return `python module [--conf path]`.

    Args:
        module: Python module to run.
        cfg: Path to the configuration file (optional).
    Returns:
        List of command line arguments.
    """
    cmd = [module]
    if cfg is not None:
        cmd += ["--conf", str(cfg)]
    if outdir is not None:
        cmd += ["--outdir", str(outdir)]
    return cmd


app = typer.Typer(help="CLI shortcuts for the phoskintime workflow")


@app.command()
def prep():
    """
    Preprocess data (processing.cleanup).
    """
    _run(["processing.cleanup"])


@app.command()
def networkmodel(
        outdir: Path | None = typer.Option(None, "--outdir", "--output-dir", file_okay=False, dir_okay=True,
                                           help="Directory for workflow outputs."),
        conf: Path | None = typer.Option(
            "config.toml", "--conf", file_okay=True, dir_okay=False, writable=False,
            help="Path to global model config file. Uses config.toml by default."
        ),
):
    """
    Run the integrated Global Model (networkmodel.runner).

    This runs the unified optimization pipeline defined in the [networkmodel]
    section of your configuration.
    """
    # Assuming the package is named 'networkmodel' and has a 'runner.py'
    _run(_python_module("networkmodel.runner", conf, outdir))


# Caches removed anywhere in the repository (except inside SKIP_DIRS).
CLEAN_RECURSIVE_DIRS = ("__pycache__", ".pytest_cache", ".mypy_cache")
CLEAN_RECURSIVE_FILE_SUFFIXES = (".pyc", ".pyo", ".nbc")  # .nbc: Numba cache
# Build artifacts removed only at the repository top level.
CLEAN_TOPLEVEL_GLOBS = ("build", "dist", "*.egg-info")
# Never descend into these: the pixi environments and git metadata contain
# directories named build/, dist/ and *.egg-info that belong to them.
CLEAN_SKIP_DIRS = (".pixi", ".git")


def clean_targets(root: Path) -> list[Path]:
    """Return the paths `clean` removes under *root*.

    Caches are matched at any depth; build/, dist/ and *.egg-info only at the top
    level of *root*. Nothing inside .pixi/ or .git/ is ever matched.
    """
    root = Path(root)
    targets: list[Path] = []
    for pattern in CLEAN_TOPLEVEL_GLOBS:
        targets.extend(p for p in root.glob(pattern) if p.name not in CLEAN_SKIP_DIRS)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        # Prune skipped directories and directories that are removed as a whole.
        keep = []
        for d in dirnames:
            if d in CLEAN_SKIP_DIRS:
                continue
            if d in CLEAN_RECURSIVE_DIRS:
                targets.append(Path(dirpath) / d)
                continue
            keep.append(d)
        dirnames[:] = keep
        targets.extend(Path(dirpath) / f for f in filenames if f.endswith(CLEAN_RECURSIVE_FILE_SUFFIXES))
    return sorted(set(targets))


@app.command()
def clean():
    """
    Remove Python/Numba caches recursively, and build/, dist/ and *.egg-info at
    the repository top level. Never touches .pixi/ or .git/.
    """
    count = 0
    for path in clean_targets(ROOT):
        if not path.exists():  # already removed with a parent directory
            continue
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
            count += 1
        except Exception as e:
            typer.echo(f"Error deleting {path}: {e}")

    typer.echo(f"Cleaned up {count} cached files and directories.")


if __name__ == "__main__":
    # Allow `python phoskintime ...`
    app()
