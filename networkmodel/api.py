"""The PhosKinTime library interface (the third way to use PhosKinTime, next to the command line and the app).

    from networkmodel import api

    conf = api.write_example("my-project")          # or your own config.toml
    report = api.validate_inputs(conf)               # what a run would read, checked without fitting
    run_dir = api.run(conf)                          # one network-model run (a subprocess, as the CLI runs it)
    results = api.read_results(run_dir)              # the run's tables (the run bundle's tables, as DataFrames)
    check = api.check_bundle(api.bundle_path(run_dir))

Every function works on files: a config.toml and a run folder. Nothing here changes the model or its numbers.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    """The ``[networkmodel]`` table of a config.toml (default: the repository's config.toml).

    Returns:
        dict: the table, plus ``_config_path`` (the resolved file).
    """
    p = Path(path).expanduser().resolve() if path else ROOT / "config.toml"
    with p.open("rb") as fh:
        raw = tomllib.load(fh)
    return {**(raw.get("networkmodel") or {}), "_config_path": str(p)}


@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        ok (bool): True if a run can build its network from these inputs.
        errors (list[str]): Why not.
        warnings (list[str]): Things a run would warn about (missing optional files, defaults used).
        counts (dict): What was read, dropped or defaulted (the run's ``inputs_report``).
    """

    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def _runtime_args(config, extra_args=(), output_dir=None):
    from networkmodel.runner import parse_runtime_args

    argv = ["--conf", str(config)] + [str(a) for a in extra_args]
    if output_dir is not None:
        argv += ["--output-dir", str(output_dir)]
    args, _ = parse_runtime_args(argv)
    return args


def validate_inputs(config=None, extra_args=()) -> ValidationReport:
    """Check what a run with this config would read, without fitting: the input files exist and parse, the KinOpt
    and TFOpt workbooks meet the file contract, the time grids match the files' time columns, and the network can be
    built (the same function every run uses, ``PosteriorObjective.build_run_system``).

    Args:
        config: config.toml (default: the repository's).
        extra_args: Command-line options of the run that override the config (e.g. ``["--kinopt", path]``).

    Returns:
        ValidationReport
    """
    import networkmodel.io as nm_io
    from common.external_results import KINOPT, TFOPT, ExternalResultsError, ExternalResultsMissing, \
        read_external_results

    config = Path(config).expanduser().resolve() if config else ROOT / "config.toml"
    errors, warnings = [], []
    with tempfile.TemporaryDirectory(prefix="phoskintime-validate-") as tmp:
        try:
            args = _runtime_args(config, extra_args, output_dir=tmp)
        except SystemExit as exc:
            return ValidationReport(False, [f"invalid options ({exc})"])
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"{config}: {exc}"])
        for key in ("kinase_net", "tf_net", "ms"):
            p = getattr(args, key, None)
            if not p or not Path(p).is_file():
                errors.append(f"{key}: file not found ({p!r})")
        rna = getattr(args, "rna", None)
        if rna and not Path(rna).is_file():
            errors.append(f"rna: file not found ({rna!r})")
        for key, contract, sheets in (("kinopt", KINOPT, ("Alpha Values", "Beta Values")),
                                      ("tfopt", TFOPT, ("Alpha Values", "Beta Values"))):
            p = getattr(args, key, None)
            try:
                read_external_results(p, contract, sheets=sheets)
            except ExternalResultsMissing as exc:
                warnings.append(f"{key}: {exc} (a run uses alpha = 1.0 and no priors for these edges)")
            except ExternalResultsError as exc:
                errors.append(f"{key}: {exc}")
        if errors:
            return ValidationReport(False, errors, warnings)
        try:
            from networkmodel.PosteriorObjective import build_run_system, live_settings

            net = build_run_system(args, {}, live_settings(args))
            counts = {**dict(nm_io.INPUT_REPORT), **(net.report or {})}
        except Exception as exc:  # noqa: BLE001
            return ValidationReport(False, [f"the network cannot be built: {exc}"], warnings)
    return ValidationReport(True, [], warnings, counts)


def run(config=None, output_dir=None, extra_args=(), *, log=None) -> Path:
    """One network-model run, as ``phoskintime run`` runs it (``python -m networkmodel.runner`` in a subprocess, so
    its worker processes and JAX state stay out of the caller).

    Args:
        config: config.toml (default: the repository's).
        output_dir: Run folder (default: the config's ``output_dir``).
        extra_args: Further runner options (``python -m networkmodel.runner --help``).
        log: A path or open text file for the run's console output (default: inherit the caller's).

    Returns:
        Path: the run folder.

    Raises:
        subprocess.CalledProcessError: the run failed.
    """
    config = Path(config).expanduser().resolve() if config else ROOT / "config.toml"
    cmd = [sys.executable, "-m", "networkmodel.runner", "--conf", str(config), *[str(a) for a in extra_args]]
    if output_dir is not None:
        cmd += ["--output-dir", str(output_dir)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    if isinstance(log, (str, Path)):
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT if log else None, check=True)
    if output_dir is None:
        output_dir = load_config(config).get("output_dir") or "results"
        output_dir = Path(output_dir) if Path(output_dir).is_absolute() else ROOT / output_dir
    return Path(output_dir).resolve()


def read_results(run_dir) -> dict:
    """The tables of a finished run as pandas DataFrames: the run bundle's tables (``trajectories``, ``parameters``,
    ``metrics``, ``multistart``, ``profile_likelihood``, ``kinase_activity``, …), without writing a bundle.

    Returns:
        dict: table name -> DataFrame, plus ``missing`` (table -> reason).
    """
    from common.bundle import build_tables

    built = build_tables(run_dir)
    return {**built.tables, "missing": {m["artifact"]: m["reason"] for m in built.missing + built.skipped}}


def bundle_path(run_dir) -> Path:
    """Where a run writes its bundle (``<run>/<run name>.pkt.zip``)."""
    from common.bundle import default_output

    return default_output(run_dir, zip=True)


def write_example(folder, **kwargs) -> Path:
    """A synthetic example project (`networkmodel.example.write_example_project`); returns its config.toml."""
    from networkmodel.example import write_example_project

    return write_example_project(folder, **kwargs)


def make_bundle(run_dir, out=None, zip: bool = False, max_input_mb: float = 50.0) -> Path:  # noqa: A002
    """Write a run bundle (`common.bundle.make_bundle`)."""
    from common.bundle import make_bundle as _make

    return _make(run_dir, out, zip=zip, max_input_mb=max_input_mb)


def check_bundle(path):
    """Check a run bundle (`common.bundle.check_bundle`)."""
    from common.bundle import check_bundle as _check

    return _check(path)
