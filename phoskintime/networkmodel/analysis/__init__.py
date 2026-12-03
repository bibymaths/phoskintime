"""Post-run analyses of PhosKinTime (``phoskintime analyze <name> ...``, the app's Results page, the library).

Each analysis is a module with its own argparse options (``phoskintime analyze <name> --help``); `ANALYSES` is the
one registry the command line and the app read. They run as ``python -m <module>`` subprocesses, so each keeps its own
process setup (multiprocessing start method, solver state).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

#: name -> (module, one-line description)
ANALYSES = {
    "summary": ("phoskintime.networkmodel.analysis.summary_table",
                "One row per run: objective, convergence, accepted starts, KKT, wall time, labels (--runs NAME=DIR ...)."),
    "profiles": ("phoskintime.networkmodel.analysis.milestone_profiles",
                 "Data-only profile likelihoods of every free parameter of finished runs, with labels and intervals."),
    "design": ("phoskintime.networkmodel.analysis.design_report",
               "Experiment-design report (T1.6): local Fisher information, near-null directions, designs D1-D6."),
    "insights": ("phoskintime.networkmodel.analysis.mechanistic_insights",
                 "Mechanistic discovery on a fitted run (--output-dir RUN)."),
    "temporal": ("phoskintime.networkmodel.analysis.temporal_sensitivity",
                 "Global sensitivity analysis over time (Saltelli/Sobol) of a fitted run (--results-dir RUN)."),
    "ensemble": ("phoskintime.networkmodel.analysis.posterior_ensemble",
                 "Dense posterior ensemble of a run: bands, phase portraits, flux, smoothing, equations (--run RUN)."),
    "kinopt-ensemble": ("phoskintime.networkmodel.analysis.kinopt_ensemble",
                        "One fit per accepted KinOpt start and the spread of parameters and labels."),
    "counts": ("phoskintime.networkmodel.analysis.analyze_tf_kin_counts",
               "Kinase and TF counts and weights from the KinOpt/TFOpt workbooks."),
    "similarity": ("phoskintime.networkmodel.analysis.curve_similarity",
                   "Fréchet distance between Observed and Estimated curves of the KinOpt/TFOpt workbooks."),
    "kinopt-tables": ("phoskintime.common.utils.tables", "Per-site LaTeX/CSV alpha/beta tables from a KinOpt workbook."),
    "subnetworks": ("phoskintime.networkmodel.analysis.export_subnetworks",
                    "Per-node subnetworks of the kinase (input2) and TF (input4) networks, in the input layouts."),
    "accumulators": ("phoskintime.networkmodel.analysis.find_protein_accumulators",
                     "Proteins whose predicted protein rises while mRNA does not (the run's model_trajectories.csv)."),
}


def command(module: str, argv=()) -> list[str]:
    """The subprocess command of ``python -m <module> <argv>``.

    Args:
        module (str): Dotted module name.
        argv: Arguments, converted to strings.

    Returns:
        list[str]: Command list using the current interpreter (``sys.executable``).
    """
    return [sys.executable, "-m", module, *[str(a) for a in argv]]


def run_module(module: str, argv=(), **kwargs) -> int:
    """Run ``python -m <module> <argv>`` with the repository root on the path; returns the exit code.

    The repository root is prepended to ``PYTHONPATH``; the working directory is ``cwd`` from ``kwargs`` (default:
    the current directory). The other ``kwargs`` go to subprocess.run (e.g. stdout).

    Args:
        module (str): Dotted module name.
        argv: Arguments for the module.
        **kwargs: ``cwd`` and further ``subprocess.run`` options.

    Returns:
        int: Exit code of the subprocess.
    """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    return subprocess.run(command(module, argv), cwd=kwargs.pop("cwd", None), env=env, **kwargs).returncode


def run_analysis(name: str, argv=(), **kwargs) -> int:
    """Run the analysis ``name`` (a key of `ANALYSES`) with its command-line options; returns the exit code.

    Args:
        name (str): Analysis name, a key of ``ANALYSES``.
        argv: Command-line arguments for the analysis module.
        **kwargs: Passed to ``run_module``.

    Returns:
        int: Exit code of the subprocess.

    Raises:
        KeyError: If ``name`` is not a known analysis.
    """
    if name not in ANALYSES:
        raise KeyError(f"unknown analysis {name!r}; known: {', '.join(ANALYSES)}")
    return run_module(ANALYSES[name][0], argv, **kwargs)
