"""Milestone profile likelihoods of finished networkmodel runs (S8; DECISIONS_S3: profiles at milestones).

For each run folder (it needs posterior_payload/, written by every run since v0.7.0): data-only profiles of every free
parameter (or ``--indices``) through the runner's own machinery (BayesianInference.run_profile_likelihood_standalone_
processes: the data-only reference with refinement rounds, one worker process per parameter, checkpointed, so an
interrupted run resumes), then the run's identifiability report (P1: networkmodel.utils.identifiability_report, the
runner's own): labels with the unstable-reference override (profiles/profile_reference_refinement.json), intervals,
the rebuild check (data term at θ̂ from the rebuild vs the fit's, picked_objectives.json; a mismatch -> every label
"not assessed") and the exact fit-inside-interval verdict (DECISIONS_S3 1: data(θ̂_fit) − f_ref <= threshold holds
for every free parameter or for none; evaluated only with a passing rebuild check and a usable reference). The profile
settings (profile_method, n_eff_rule, observation model) are the run's own (metadata.json).

Writes <run>/profiles/ (as the runner does) and <out>/<run name>_labels.csv, <out>/milestone_profiles.md.

Entry points: ``main`` (command line), ``report`` / ``labels`` (report / label table of one run), ``base_label``.

Usage:

    pixi run phoskintime analyze profiles --runs <run1> [<run2> ...] --out <folder>
             [--grid-size 10] [--workers 1] [--indices 0,3,5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def free_indices(run: Path) -> list[int]:
    """Indices of the free parameters of a run (upper bound > lower bound in ``posterior_payload/``).

    Args:
        run (Path): Run folder.

    Returns:
        list[int]: Parameter indices.
    """
    payload = run / "posterior_payload"
    lo, hi = np.load(payload / "posterior_lower.npy"), np.load(payload / "posterior_upper.npy")
    return [int(i) for i in np.flatnonzero(hi > lo)]


BASE_LABELS = ("estimate (two-sided)", "upper limit only", "lower limit only", "not identifiable (flat)", "not assessed")


def base_label(label: str) -> str:
    """The label without its qualifiers ("(approximate: …)", "(lower side not assessed)"): the longest base it starts
    with. (A greedy regex on the last parenthesis also removed "(two-sided)" and "(flat)".)

    Args:
        label (str): Full label.

    Returns:
        str: The matching base label from ``BASE_LABELS``, or the label unchanged if none matches.
    """
    label = str(label)
    hits = [b for b in BASE_LABELS if label.startswith(b)]
    return max(hits, key=len) if hits else label


def fit_data_term(run: Path) -> float:
    """Data term of the fit at θ̂ (objective minus prior term), as the runner computes it for the rebuild check.

    Reads ``picked_objectives.json`` (``scalar_score`` and the loss breakdown, written by every run); the prior term
    defaults to 0 when the breakdown has none.

    Args:
        run (Path): Run folder.

    Returns:
        float: The data term, NaN if the file or ``scalar_score`` is missing (the rebuild check then fails).
    """
    path = run / "picked_objectives.json"
    if not path.is_file():
        return float("nan")
    rec = json.loads(path.read_text())
    if "scalar_score" not in rec:
        return float("nan")
    return float(rec["scalar_score"]) - float(rec.get("prior", 0.0))


def read_refinement(run: Path) -> dict | None:
    """The reference refinement record of the run's profiles (``profiles/profile_reference_refinement.json``).

    Args:
        run (Path): Run folder.

    Returns:
        dict | None: The record (``unstable_parameters``, ...), None if absent.
    """
    path = run / "profiles" / "profile_reference_refinement.json"
    return json.loads(path.read_text()) if path.is_file() else None


def report(run: Path, summary: pd.DataFrame, reference: dict, refinement: dict | None = None) -> dict:
    """The identifiability report of one run (``networkmodel.utils.identifiability_report``, as the runner uses it).

    Args:
        run (Path): Run folder (reads ``posterior_payload/``, ``picked_objectives.json`` and, without
            ``refinement``, ``profiles/profile_reference_refinement.json``).
        summary (pd.DataFrame): Profile summary with a ``parameter_name`` column.
        reference (dict): Profile reference (``f_ref``, ``threshold``; optional ``theta_ref``, ``status``,
            ``usable``, ``f_at_theta_hat``).
        refinement (dict | None): Refinement record; None reads it from the run folder.

    Returns:
        dict: The report (labels, table, fit_inside_interval, rebuild_check, note, meta, ...).
    """
    from networkmodel.utils import identifiability_report

    payload = run / "posterior_payload"
    names = json.loads((payload / "posterior_parameter_names.json").read_text())
    lo, hi = np.load(payload / "posterior_lower.npy"), np.load(payload / "posterior_upper.npy")
    theta_hat = np.load(payload / "posterior_theta0.npy")
    if refinement is None:
        refinement = read_refinement(run)
    return identifiability_report(summary, reference, refinement, names, theta_hat, lo, hi,
                                  data_fit=fit_data_term(run))


def labels(run: Path, summary: pd.DataFrame, reference: dict, refinement: dict | None = None) -> pd.DataFrame:
    """Identifiability label, interval and fit-inside-interval verdict of every profiled parameter (P1: the same
    report as the runner's, ``networkmodel.utils.identifiability_report``).

    Values are on the physical scale (``logaddexp`` mapping). Parameters still beaten after the last refinement round
    are "not assessed (reference unstable)" without an interval; if the data term at θ̂ from the rebuild
    (``reference["f_at_theta_hat"]``) differs from the fit's (``picked_objectives.json``) every label is "not
    assessed"; the fit-inside-interval verdict (one per run, repeated on every row) is None unless the rebuild check
    passes and the reference is usable. Data-only values and intervals are NaN without a usable reference.

    Args:
        run (Path): Run folder (see ``report``).
        summary (pd.DataFrame): Profile summary with a ``parameter_name`` column.
        reference (dict): Profile reference.
        refinement (dict | None): Refinement record; None reads it from the run folder.

    Returns:
        pd.DataFrame: One row per parameter: parameter, label, value_fit, value_data_only, lower, upper,
        n_usable_below, n_usable_above, fit_inside_interval, better_points, reference_status, reference_usable,
        rebuild_ok, note.
    """
    return report(run, summary, reference, refinement)["table"]


def main(argv=None) -> int:
    """Command-line entry point: profile every run and write the label CSVs and ``milestone_profiles.md``.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    from networkmodel import parameterisation as P
    from networkmodel.BayesianInference import run_profile_likelihood_standalone_processes

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--indices", default="")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Milestone profiles (data-only profile likelihoods)", "",
          "| run | threshold | f_ref | reference status | two-sided | upper only | lower only | flat | not assessed | "
          "data term at θ̂ − f_ref | rebuild check | fit inside interval |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for run in map(Path, args.runs):
        P.set_mode_from_run(run)
        payload = run / "posterior_payload" / "posterior_run_config.json"
        idx = [int(i) for i in args.indices.split(",") if i.strip()] or free_indices(run)
        res = run_profile_likelihood_standalone_processes(run_config_path=payload, output_dir=run,
                                                          parameter_indices=idx, grid_size=args.grid_size,
                                                          max_workers=args.workers)
        ref = res.get("reference") or json.loads((run / "profiles" / "profile_reference.json").read_text())
        rep = report(run, res["summary"], ref, res.get("refinement"))
        tab = rep["table"]
        tab.to_csv(out / f"{run.name}_labels.csv", index=False)
        c = tab["label"].map(base_label).value_counts()
        excess = rep["rebuild_check"]["data_terms_fit"] - float(ref["f_ref"]) if rep["rebuild_check"] else np.nan
        inside = rep["fit_inside_interval"]
        rebuild = "—" if rep["rebuild_check"] is None else ("ok" if rep["rebuild_check"]["ok"] else "mismatch")
        md.append(f"| {run.name} | {float(ref['threshold']):.4g} | {float(ref['f_ref']):.8g} | {ref.get('status')} | "
                  f"{c.get('estimate (two-sided)', 0)} | {c.get('upper limit only', 0)} | "
                  f"{c.get('lower limit only', 0)} | {c.get('not identifiable (flat)', 0)} | "
                  f"{c.get('not assessed', 0)} | {excess:.4g} ({excess / float(ref['threshold']):.2f} × threshold) | "
                  f"{rebuild} | {'not evaluated' if inside is None else inside} |")
        if rep["note"]:
            notes.append(f"- {run.name}: {rep['note']}")
    if notes:
        md += ["", "Notes:", ""] + notes
    (out / "milestone_profiles.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[milestone_profiles] wrote {out / 'milestone_profiles.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
