"""Post-run analyses of PhosKinTime (``phoskintime analyze <name> ...``, the app's Results page, the library).

Each analysis is a module with its own argparse options (``phoskintime analyze <name> --help``); `ANALYSES` is the
one registry the command line and the app read. They run as ``python -m <module>`` subprocesses, so each keeps its own
process setup (multiprocessing start method, JAX state).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: name -> (module, one-line description)
ANALYSES = {
    "summary": ("networkmodel.analysis.summary_table",
                "One row per run: objective, convergence, accepted starts, KKT, wall time, labels (--runs NAME=DIR ...)."),
    "profiles": ("networkmodel.analysis.milestone_profiles",
                 "Data-only profile likelihoods of every free parameter of finished runs, with labels and intervals."),
    "design": ("networkmodel.analysis.design_report",
               "Experiment-design report (T1.6): local Fisher information, near-null directions, designs D1-D6."),
    "insights": ("networkmodel.analysis.mechanistic_insights",
                 "Mechanistic discovery on a fitted run (--output-dir RUN)."),
    "temporal": ("networkmodel.analysis.temporal_sensitivity",
                 "Global sensitivity analysis over time (Saltelli/Sobol) of a fitted run (--results-dir RUN)."),
    "kinopt-ensemble": ("networkmodel.analysis.kinopt_ensemble",
                        "One fit per accepted KinOpt start and the spread of parameters and labels."),
    "counts": ("networkmodel.analysis.analyze_tf_kin_counts",
               "Kinase and TF counts and weights from the KinOpt/TFOpt workbooks."),
    "similarity": ("networkmodel.analysis.curve_similarity",
                   "Fréchet distance between Observed and Estimated curves of the KinOpt/TFOpt workbooks."),
    "kinopt-tables": ("common.utils.tables", "Per-site LaTeX/CSV alpha/beta tables from a KinOpt workbook."),
    "subnetworks": ("networkmodel.analysis.export_subnetworks",
                    "Per-node subnetworks of the kinase (input2) and TF (input4) networks, in the input layouts."),
    "accumulators": ("networkmodel.analysis.find_protein_accumulators",
                     "Proteins whose predicted protein rises while mRNA does not (pred_prot / pred_rna CSVs)."),
}


def command(module: str, argv=()) -> list[str]:
    """The subprocess command of ``python -m <module> <argv>``."""
    return [sys.executable, "-m", module, *[str(a) for a in argv]]


def run_module(module: str, argv=(), **kwargs) -> int:
    """Run ``python -m <module> <argv>`` from the repository root with the repository on the path; returns the exit
    code. ``kwargs`` go to subprocess.run (e.g. stdout)."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    return subprocess.run(command(module, argv), cwd=kwargs.pop("cwd", None), env=env, **kwargs).returncode


def run_analysis(name: str, argv=(), **kwargs) -> int:
    """Run the analysis ``name`` (a key of `ANALYSES`) with its command-line options; returns the exit code."""
    if name not in ANALYSES:
        raise KeyError(f"unknown analysis {name!r}; known: {', '.join(ANALYSES)}")
    return run_module(ANALYSES[name][0], argv, **kwargs)
