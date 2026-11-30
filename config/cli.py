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

# write / check / summarise the run bundle of a finished network-model run (phoskintime-vis reads it)
pixi run phoskintime bundle create <run folder> [--zip] [--out PATH]
pixi run phoskintime bundle verify <bundle folder or .pkt.zip>
pixi run phoskintime bundle inspect <bundle folder or .pkt.zip>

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


bundle_app = typer.Typer(help="Run bundles (<run>.pkt / .pkt.zip): the versioned, checksummed export of a "
                                "network-model run that phoskintime-vis reads (contract: contracts/phoskintime/1.0).")
app.add_typer(bundle_app, name="bundle")


@bundle_app.command("create")
def bundle_create(
        run_dir: Path | None = typer.Argument(None, exists=True, file_okay=False, dir_okay=True,
                                              help="Folder of a finished network-model run."),
        out: Path | None = typer.Option(None, "--out", help="Bundle folder or, with --zip, zip file "
                                        "(default: <run>/<run name>.pkt[.zip]); with --synthetic-fixtures the folder "
                                        "for network.pkt and network.pkt.zip."),
        as_zip: bool = typer.Option(False, "--zip", help="Write <name>.pkt.zip instead of a folder."),
        max_input_mb: float = typer.Option(50.0, "--max-input-mb", help="Copy inputs up to this size; larger ones "
                                           "are referenced by sha256."),
        synthetic_fixtures: bool = typer.Option(False, "--synthetic-fixtures", help="Write bundles of a small "
                                                "synthetic run (no data; test fixtures for phoskintime-vis)."),
):
    """Write the bundle of a finished network-model run (the run folder is not modified)."""
    from common.bundle import BundleError, check_bundle, make_bundle

    try:
        if synthetic_fixtures:
            from common.bundle.synthetic import write_synthetic_fixtures
            paths = write_synthetic_fixtures(out or Path("bundle_fixtures"))
        elif run_dir is None:
            raise typer.BadParameter("give a run folder (or --synthetic-fixtures)")
        else:
            paths = [make_bundle(run_dir, out, zip=as_zip, max_input_mb=max_input_mb)]
    except BundleError as exc:
        typer.echo(f"[bundle] {exc}", err=True)
        raise typer.Exit(code=2)
    for p in paths:
        res = check_bundle(p)
        typer.echo(f"[bundle] wrote {p} ({'ok' if res.ok else 'INVALID'})")
        if not res.ok:
            for e in res.errors:
                typer.echo(f"  error: {e}", err=True)
            raise typer.Exit(code=1)


@bundle_app.command("verify")
def bundle_verify(bundle: Path = typer.Argument(..., exists=True, help="Bundle folder or .pkt.zip.")):
    """Check a bundle against the contract: manifest schema, sha256 and size of every file, no unlisted files, table
    columns and dtypes, every contract table present or declared missing, order hashes, copied inputs."""
    from common.bundle import check_bundle

    res = check_bundle(bundle)
    for w in res.warnings:
        typer.echo(f"warning: {w}")
    for e in res.errors:
        typer.echo(f"error: {e}", err=True)
    typer.echo("ok" if res.ok else "INVALID")
    if not res.ok:
        raise typer.Exit(code=1)


@bundle_app.command("inspect")
def bundle_inspect(bundle: Path = typer.Argument(..., exists=True, help="Bundle folder or .pkt.zip.")):
    """Summarise a bundle: producer, model, tables (rows), arrays (shapes), missing and skipped artifacts."""
    import json

    from common.bundle.contract import BundleSource

    m = json.loads(BundleSource(bundle).read("manifest.json"))
    pr = m.get("producer", {})
    typer.echo(f"{m.get('bundle_id')}  schema {m.get('bundle_schema')}  created {m.get('created_utc')}")
    typer.echo(f"producer: phoskintime {pr.get('phoskintime_version')} @ {pr.get('git_commit')}; "
               f"model {m.get('model', {}).get('model_id')} ({', '.join(m.get('workflows', []))})")
    for f in m.get("files", []):
        if f.get("kind") == "table":
            typer.echo(f"  table  {f['table']:<22} {f.get('rows')} rows")
        elif f.get("kind") == "array":
            typer.echo(f"  array  {f['array']['name']:<22} shape {f['array'].get('shape')}")
    for key in ("missing", "skipped"):
        for item in m.get(key, []):
            typer.echo(f"  {key:<8} {item.get('artifact'):<22} {item.get('reason')}")
    for w in m.get("warnings", []):
        typer.echo(f"  warning {w.get('code', '')}: {w.get('message')}")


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
