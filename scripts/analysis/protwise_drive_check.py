#!/usr/bin/env python3
"""Entry check for the protwise kinase drive (KNOWN_ISSUES P10, [ode] kinase_drive = "kinopt").

ROADMAP check: "on synthetic transient data the driven model fits transients the current model cannot".

A synthetic gene (one protein, two sites S1, S2) is driven by two kinases K1, K2 with transient protein series
K(t) = 1 + a·(t/τ)·exp(1 − t/τ) on the protein time grid. Observations (mRNA on the configured RNA grid, protein and
both sites on the protein grid) are simulated with the DRIVEN distributive model at known parameters plus seeded
multiplicative Gaussian noise. Both the constant model (kinase_drive = "constant") and the driven model are then
fitted with protwise's own per-gene fitting code (protwise.paramest.normest.normest, the function behind
estimate_parameters/process_gene) from the same initial-condition policy (ic_policy "steady_state", t0 data used).

Pass: driven objective < 0.5 × constant objective AND every fitted phosphorylation rate S_j of the driven fit is within
a factor 2 of its true value. (A and B are not separately identifiable here, because R starts at its steady state A/B
and stays there; they are reported, not checked.)

Usage:
    pixi run python scripts/analysis/protwise_drive_check.py --out results_checks/protwise_drive --seed 0

Writes <out>/protwise_drive_check.json and <out>/protwise_drive_check.md. Exit code 0 on pass, 1 on fail.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TIME_GRID = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
MODEL = "distmod"
GENE = "SYN"
SITES = ["S1", "S2"]
# Kinase transients: K(t) = 1 + a (t/τ) exp(1 − t/τ) (peak 1 + a at t = τ).
KINASES = {"K1": {"a": 2.0, "tau": 5.0}, "K2": {"a": 1.5, "tau": 30.0}}
ALPHA = [(GENE, "S1", "K1", 0.8), (GENE, "S1", "K2", 0.2), (GENE, "S2", "K1", 0.3), (GENE, "S2", "K2", 0.7)]
# True parameters A, B, C, D, S1, S2, D1, D2 (per minute).
TRUE_PARAMS = {"A": 1.0, "B": 0.5, "C": 0.3, "D": 0.1, "S1": 0.8, "S2": 0.4, "D1": 0.3, "D2": 0.6}
BOUNDS = {"A": (0.01, 3.0), "B": (0.01, 3.0), "C": (0.01, 3.0), "D": (0.01, 3.0), "S(i)": (0.01, 3.0),
          "D(i)": (0.01, 3.0)}
OBJECTIVE_RATIO_MAX = 0.5
RATE_FACTOR_MAX = 2.0


def transient(t, a, tau):
    t = np.asarray(t, dtype=np.float64)
    return 1.0 + a * (t / tau) * np.exp(1.0 - t / tau)


def _shape(y, t):
    """Relaxation-vs-transient summary of one series: interior extremum (non-monotone), peak deviation from t0."""
    y = np.asarray(y, dtype=np.float64)
    d = np.diff(y)
    d = d[np.abs(d) > 1e-9 * max(1.0, float(np.max(np.abs(y))))]
    sign_changes = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 1 else 0
    dev = y - y[0]
    k = int(np.argmax(np.abs(dev)))
    return {"monotone": sign_changes == 0, "direction_changes": sign_changes, "peak_time": float(t[k]),
            "peak_deviation_from_t0": float(dev[k]), "end_minus_t0": float(dev[-1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="Output directory for the JSON and markdown reports.")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the observation noise.")
    ap.add_argument("--noise", type=float, default=0.02, help="Relative (multiplicative) noise level.")
    args = ap.parse_args(argv)

    import protwise.paramest.normest as normest_mod  # enables JAX float64
    from config.constants import TIME_POINTS_RNA, get_param_names
    from networkmodel.backend import DiffraxSolverConfig, solve_diffrax
    from protwise.models.diffrax_solver import make_local_model_rhs, rna_time_grid, split_flat_fit
    from protwise.models.kinase_drive import ProtwiseDriveInputs
    from protwise.steady.initdata import InitialCondition

    # normest reads the model from config.constants.ODE_MODEL at import; fix it for this check (as in
    # examples/protwise_optimization_sanity.py).
    normest_mod.ODE_MODEL = MODEL

    t = np.asarray(TIME_GRID, dtype=np.float64)
    rna_t = np.asarray(TIME_POINTS_RNA, dtype=np.float64)
    n = len(SITES)
    names = get_param_names(n, MODEL)
    true = np.asarray([TRUE_PARAMS[k] for k in names], dtype=np.float64)

    # Drive inputs in the workflow's own formats: KinOpt "Alpha Values" and an MS table (protein rows: empty Psite).
    alpha_df = pd.DataFrame(ALPHA, columns=["Gene", "Psite", "Kinase", "Alpha"])
    ms = pd.DataFrame([{"GeneID": k, "Psite": np.nan, **{f"x{i + 1}": v for i, v in enumerate(transient(t, **p))}}
                       for k, p in KINASES.items()])
    drive, drive_report = ProtwiseDriveInputs.from_tables(alpha_df, ms, t).for_gene(GENE, SITES)
    if drive is None:
        raise RuntimeError(f"synthetic drive not built: {drive_report}")

    # Truth: the driven model from the steady state of the constant model (u(t0) = 1) at the true parameters.
    ic_true = InitialCondition(GENE, MODEL, n, np.full((1, t.size), np.nan), np.full((n, t.size), np.nan),
                               policy="steady_state")
    y0_true = ic_true.value(true)
    grid, t_idx, rna_idx = rna_time_grid(t, rna_t.size, rna_t)
    sol = np.asarray(solve_diffrax(y0_true, grid, params=true, rhs=make_local_model_rhs(MODEL, n, drive),
                                   config=DiffraxSolverConfig()), dtype=np.float64)
    rng = np.random.default_rng(args.seed)
    R_true, P_true, X_true = sol[rna_idx, 0], sol[t_idx, 1], sol[t_idx, 2:2 + n].T
    R_obs = (R_true * (1.0 + args.noise * rng.standard_normal(R_true.shape))).reshape(1, -1)
    P_obs = (P_true * (1.0 + args.noise * rng.standard_normal(P_true.shape))).reshape(1, -1)
    X_obs = X_true * (1.0 + args.noise * rng.standard_normal(X_true.shape))

    fits = {}
    for label, d in (("constant", None), ("driven", drive)):
        ic = InitialCondition(GENE, MODEL, n, P_obs, X_obs, policy="steady_state")  # as process_gene does
        kw = {} if d is None else {"drive": d}
        est, model_fits, _errors, _reg, opt_info = normest_mod.normest(f"{GENE}_{label}", P_obs, X_obs, R_obs, ic, n,
                                                                       t, BOUNDS, **kw)
        params = np.asarray(est[-1], dtype=np.float64)
        r_fit, p_fit, x_fit = split_flat_fit(model_fits[0][1], n, t.size, rna_t.size)
        fits[label] = {
            "objective": float(opt_info["best_objective"]),
            "optimizer_status": opt_info.get("status"),
            "iterations": opt_info.get("iterations"),
            "params": dict(zip(names, map(float, params))),
            "rate_factor_vs_true": {k: float(max(v / tv, tv / v)) if v > 0 else float("inf")
                                    for k, v, tv in zip(names, params, true)},
            "shape": {"protein": _shape(p_fit, t), **{s: _shape(x_fit[j], t) for j, s in enumerate(SITES)}},
            "sse": {"mrna": float(np.sum((r_fit - R_obs.ravel()) ** 2)),
                    "protein": float(np.sum((p_fit - P_obs.ravel()) ** 2)),
                    **{s: float(np.sum((x_fit[j] - X_obs[j]) ** 2)) for j, s in enumerate(SITES)}},
        }

    data_shape = {"protein": _shape(P_obs.ravel(), t), **{s: _shape(X_obs[j], t) for j, s in enumerate(SITES)}}
    ratio = fits["driven"]["objective"] / fits["constant"]["objective"] if fits["constant"]["objective"] > 0 \
        else float("inf")
    s_names = [k for k in names if k.startswith("S")]
    s_factors = {k: fits["driven"]["rate_factor_vs_true"][k] for k in s_names}
    pass_objective = bool(ratio < OBJECTIVE_RATIO_MAX)
    pass_rates = bool(all(f <= RATE_FACTOR_MAX for f in s_factors.values()))
    passed = pass_objective and pass_rates

    report = {
        "check": "protwise kinase drive entry check (KNOWN_ISSUES P10)",
        "seed": args.seed, "noise_relative": args.noise, "model": MODEL, "time_grid": TIME_GRID,
        "rna_grid": [float(x) for x in rna_t], "kinases": KINASES, "alpha": ALPHA, "true_params": TRUE_PARAMS,
        "bounds": {k: list(v) for k, v in BOUNDS.items()}, "drive_report": drive_report,
        "u_true_at_grid": {s: [float(v) for v in row] for s, row in zip(SITES, drive.u_many(t))},
        "data_shape": data_shape, "fits": fits,
        "objective_ratio_driven_over_constant": float(ratio),
        "criteria": {"objective_ratio_max": OBJECTIVE_RATIO_MAX, "rate_factor_max": RATE_FACTOR_MAX,
                     "rates_checked": s_names},
        "pass_objective": pass_objective, "pass_rates": pass_rates, "passed": passed,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protwise_drive_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# protwise kinase drive entry check (P10)", "",
             f"seed {args.seed}, relative noise {args.noise}, model {MODEL}; data simulated with the driven model.", "",
             "| fit | objective | status | " + " | ".join(names) + " |",
             "|---|---|---|" + "---|" * len(names),
             "| true | | | " + " | ".join(f"{v:.4g}" for v in true) + " |"]
    for label in ("constant", "driven"):
        f = fits[label]
        lines.append(f"| {label} | {f['objective']:.6g} | {f['optimizer_status']} | "
                     + " | ".join(f"{f['params'][k]:.4g}" for k in names) + " |")
    lines += ["", "Relaxation vs transient (peak time, peak deviation from t0, monotone):", "",
              "| series | data | constant fit | driven fit |", "|---|---|---|---|"]
    for key in ["protein"] + SITES:
        cells = [data_shape[key], fits["constant"]["shape"][key], fits["driven"]["shape"][key]]
        lines.append(f"| {key} | " + " | ".join(
            f"{c['peak_time']:g} min, {c['peak_deviation_from_t0']:+.3g}, {'monotone' if c['monotone'] else 'transient'}"
            for c in cells) + " |")
    lines += ["", f"Objective ratio driven / constant: {ratio:.4g} (pass if < {OBJECTIVE_RATIO_MAX}): "
                  f"{'PASS' if pass_objective else 'FAIL'}",
              "Driven fit, S_j factor vs true: " + ", ".join(f"{k} {v:.3g}" for k, v in s_factors.items())
              + f" (pass if <= {RATE_FACTOR_MAX}): {'PASS' if pass_rates else 'FAIL'}", "",
              f"**{'PASS' if passed else 'FAIL'}**", ""]
    (out / "protwise_drive_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
