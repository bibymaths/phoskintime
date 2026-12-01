"""Milestone profile likelihoods of finished networkmodel runs (S8; DECISIONS_S3: profiles at milestones).

For each run folder (it needs posterior_payload/, written by every run since v0.7.0): data-only profiles of every free
parameter (or ``--indices``) through the runner's own machinery (BayesianInference.run_profile_likelihood_standalone_
processes: the data-only reference with refinement rounds, one worker process per parameter, checkpointed, so an
interrupted run resumes), then the labels (networkmodel.utils.identifiability_from_profile), intervals and the exact
fit-inside-interval verdict (DECISIONS_S3 1: data(θ̂_fit) − f_ref <= threshold holds for every free parameter or for
none). The profile settings (profile_method, n_eff_rule, observation model) are the run's own (metadata.json).

Writes <run>/profiles/ (as the runner does) and <out>/<run name>_labels.csv, <out>/milestone_profiles.md.

Entry points: ``main`` (command line), ``labels`` (label table of one run), ``base_label``.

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


def labels(run: Path, summary: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Identifiability label, interval and fit-inside-interval verdict of every profiled parameter.

    Values are reported on the physical scale (``logaddexp`` mapping). The fit-inside-interval verdict is one value
    per run, repeated on every row.

    Args:
        run (Path): Run folder (reads ``posterior_payload/``).
        summary (pd.DataFrame): Profile summary with a ``parameter_name`` column.
        reference (dict): Profile reference (``f_ref``, ``threshold``; optional ``theta_ref``, ``status``,
            ``f_at_theta_hat``).

    Returns:
        pd.DataFrame: One row per parameter (label, fitted and data-only values, interval, usable points,
        ``fit_inside_interval``, number of better points).
    """
    from networkmodel import parameterisation as P
    from networkmodel.utils import identifiability_from_profile

    payload = run / "posterior_payload"
    names = json.loads((payload / "posterior_parameter_names.json").read_text())
    lo, hi = np.load(payload / "posterior_lower.npy"), np.load(payload / "posterior_upper.npy")
    theta_hat = np.load(payload / "posterior_theta0.npy")
    th_ref = np.asarray(reference.get("theta_ref", theta_hat), dtype=float)
    f_ref, thr = float(reference["f_ref"]), float(reference["threshold"])
    sp = lambda x: float(P.to_physical_np(x, "logaddexp"))  # noqa: E731
    data_fit = float(reference.get("f_at_theta_hat", np.nan))
    # One verdict per run (repeated on every row): the fit's data term lies within the profile threshold of the
    # data-only optimum, i.e. θ̂ is inside the data-only confidence region at the profile threshold.
    inside = bool(np.isfinite(data_fit) and data_fit - f_ref <= thr)
    rows = []
    for pname, pdf in summary.groupby("parameter_name"):
        j = names.index(pname)
        r = identifiability_from_profile(pdf, f_ref=f_ref, threshold=thr, reference_status=str(reference.get(
            "status", "")), center_physical=sp(th_ref[j]), bounds_physical=(sp(lo[j]), sp(hi[j])))
        rows.append({"parameter": pname, "label": r["label"], "value_fit": sp(theta_hat[j]),
                     "value_data_only": sp(th_ref[j]), "lower": r["interval"][0], "upper": r["interval"][1],
                     "n_usable_below": r["n_usable"]["below"], "n_usable_above": r["n_usable"]["above"],
                     "fit_inside_interval": inside, "better_points": len(r["better_points"])})
    return pd.DataFrame(rows)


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
          "data term at θ̂ − f_ref | fit inside interval |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in map(Path, args.runs):
        P.set_mode_from_run(run)
        payload = run / "posterior_payload" / "posterior_run_config.json"
        idx = [int(i) for i in args.indices.split(",") if i.strip()] or free_indices(run)
        res = run_profile_likelihood_standalone_processes(run_config_path=payload, output_dir=run,
                                                          parameter_indices=idx, grid_size=args.grid_size,
                                                          max_workers=args.workers)
        ref = res.get("reference") or json.loads((run / "profiles" / "profile_reference.json").read_text())
        tab = labels(run, res["summary"], ref)
        tab.to_csv(out / f"{run.name}_labels.csv", index=False)
        c = tab["label"].map(base_label).value_counts()
        excess = float(ref.get("f_at_theta_hat", np.nan)) - float(ref["f_ref"])
        md.append(f"| {run.name} | {float(ref['threshold']):.4g} | {float(ref['f_ref']):.8g} | {ref.get('status')} | "
                  f"{c.get('estimate (two-sided)', 0)} | {c.get('upper limit only', 0)} | "
                  f"{c.get('lower limit only', 0)} | {c.get('not identifiable (flat)', 0)} | "
                  f"{c.get('not assessed', 0)} | {excess:.4g} ({excess / float(ref['threshold']):.2f} × threshold) | "
                  f"{bool(tab['fit_inside_interval'].all()) if len(tab) else '—'} |")
    (out / "milestone_profiles.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[milestone_profiles] wrote {out / 'milestone_profiles.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
