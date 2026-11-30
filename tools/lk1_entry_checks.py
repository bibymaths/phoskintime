"""LK-1 entry checks on synthetic data (ROADMAP LK-1 ENTRY CHECK; DECISIONS_IO 5 for N36).

The checks use PhosKinTime's own pieces (networkmodel.backend.log_fc_gaussian_nll and likelihood rows,
networkmodel.utils.profile_threshold / n_eff_autocorrelation, networkmodel.optimizers.minimize_bounded,
networkmodel.profile_walk.walk_profile) on a small model with a closed-form trajectory, so that hundreds of replicate
fits take minutes:

    R(t) = A/B + (1 − A/B)·exp(−B t),  R(0) = 1,  observed: ln FC(t_k) = ln R(t_k) + ε_k

on the measured protein/RNA times (14 times from 0.5 to 960 min), three series with different (A, B),
θ = (ln A_s, ln B_s) per series (6 parameters, 42 observations).

1. σ recovered: R replicates with iid ε ~ N(0, σ²); σ̂ (profiled) vs σ; the ML estimate is biased by √((n − p)/n).
2. Coverage: per replicate and parameter, the likelihood-ratio statistic at the true value, 2·(min NLL with θ_j fixed
   at the truth − min NLL), against χ²(1, 0.95): the fraction below it is the coverage of the exact profile interval
   (target ≈ 0.95).
3. N36 (GP-smoothed data): ε replaced by Gaussian-kernel-smoothed white noise (correlated in time, same marginal σ);
   coverage with the plain threshold and with the threshold inflated by n / n_eff from the residual autocorrelation
   (n_eff_rule "autocorrelation").
4. Profile valley: a two-basin objective where the reference sits in the upper basin and the fitted optimum θ̂ in the
   lower one; the legacy walk stays in the upper basin, the continuation walk (warm start from θ̂ + envelope check)
   finds the lower valley.

Usage: pixi run python scripts/analysis/lk1_entry_checks.py --out <folder> [--reps 200] [--seed 0]
Writes <out>/lk1_entry_checks.json and .md; exit code 0 if every check passes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# the protein grid without t = 0 (FC = 1 there by construction) plus the RNA-only time 15 min
T_RNA = np.array([0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 15.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0])
TRUE = np.log(np.array([[0.02, 0.01], [0.15, 0.05], [0.004, 0.008]]))  # (ln A, ln B) per series
LOWER, UPPER = np.log(1e-4), np.log(10.0)
CHI2_95 = 3.841458820694124


def _setup():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from networkmodel.backend import log_fc_gaussian_nll

    t = jnp.asarray(T_RNA)
    n_series = TRUE.shape[0]

    def log_fc(theta):
        th = theta.reshape(n_series, 2)
        A, B = jnp.exp(th[:, 0:1]), jnp.exp(th[:, 1:2])
        R = A / B + (1.0 - A / B) * jnp.exp(-B * t[None, :])
        return jnp.log(jnp.maximum(R, 1e-12))  # (series, times)

    def make_nll(z):
        z = np.asarray(z, dtype=float).ravel()
        rows = {"mrna": {"index": np.arange(z.size), "z": z, "w": np.ones(z.size), "n": z.size, "sum_log_w": 0.0}}

        def nll(theta):
            pred = jnp.exp(log_fc(theta)).ravel()
            return log_fc_gaussian_nll({"mrna": (pred, None, None)}, rows, noise_sigma="profiled")[0]
        return nll

    return log_fc, make_nll


def _fit(nll, theta0, mask=None):
    from networkmodel.optimizers import minimize_bounded

    lo, hi = np.full(theta0.size, LOWER), np.full(theta0.size, UPPER)
    res = minimize_bounded(nll, theta0, lo, hi, optimizer="lbfgsb", fixed_mask=mask,
                           fixed_values=None if mask is None else theta0, diagnostics=False)
    return res.theta, float(res.final_objective)


def _smooth_noise(rng, shape, sigma, width):
    """Gaussian-kernel-smoothed white noise on the time index (correlated), rescaled to marginal sd sigma."""
    raw = rng.normal(size=(shape[0], shape[1] + 6 * width))
    k = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    sm = np.array([np.convolve(r, k / np.sqrt(np.sum(k ** 2)), mode="valid") for r in raw])[:, :shape[1]]
    return sigma * sm


def coverage_run(reps, sigma, seed, smoothing_width=0):
    from networkmodel.utils import n_eff_autocorrelation

    log_fc, make_nll = _setup()
    rng = np.random.default_rng(seed)
    truth = TRUE.ravel()
    clean = np.asarray(log_fc(truth))
    p = truth.size
    sig_hat, covered_plain, covered_ac, rho = [], [], [], []
    for _ in range(reps):
        noise = rng.normal(scale=sigma, size=clean.shape) if not smoothing_width else \
            _smooth_noise(rng, clean.shape, sigma, smoothing_width)
        z = clean + noise
        nll = make_nll(z)
        start = truth + rng.normal(scale=0.1, size=p)
        theta_hat, f_min = _fit(nll, start)
        resid = z - np.asarray(log_fc(theta_hat))
        sig_hat.append(float(np.sqrt(np.mean(resid ** 2))))
        ne = n_eff_autocorrelation({"mrna": list(resid)})
        rho.append(ne["mrna"]["rho"])
        infl = ne["total"]["inflation"]
        for j in range(p):
            th = theta_hat.copy()
            th[j] = truth[j]
            mask = np.zeros(p, bool)
            mask[j] = True
            _, f_j = _fit(nll, th, mask)
            stat = 2.0 * (min(f_j, 1e300) - f_min)
            covered_plain.append(stat <= CHI2_95)
            covered_ac.append(stat <= CHI2_95 * infl)
    n = clean.size
    return {"reps": reps, "sigma_true": sigma, "n": n, "p": p, "sigma_hat_mean": float(np.mean(sig_hat)),
            "sigma_hat_bias_corrected_mean": float(np.mean(sig_hat) * np.sqrt(n / (n - p))),
            "coverage_plain": float(np.mean(covered_plain)), "coverage_autocorrelation": float(np.mean(covered_ac)),
            "rho_mean": float(np.nanmean(rho)), "smoothing_width": smoothing_width}


def valley_check():
    import jax.numpy as jnp

    from networkmodel.profile_walk import walk_profile

    tau = 0.05

    def f(th):
        a, b = th[0], th[1]
        f1 = 1.0 + a ** 2 + 4.0 * (b - 1.0) ** 2
        f2 = (a - 2.0) ** 2 + 4.0 * (b + 1.0) ** 2
        return -tau * jnp.logaddexp(-f1 / tau, -f2 / tau)

    lo, hi = np.array([-3.0, -3.0]), np.array([3.0, 3.0])
    theta_ref = np.array([0.0, 1.0])  # the upper basin's minimum (f ≈ 1)
    theta_hat = np.array([2.0, -1.0])  # the lower basin (f ≈ 0)
    grid = {"below": [], "above": [0.5, 1.0, 1.5, 2.0, 2.5]}
    out = {}
    for method in ("legacy", "continuation"):
        rows = walk_profile(f, lo, hi, np.zeros(2, bool), 0, theta_ref, grid, method=method, theta_hat=theta_hat,
                            f_ref=1.0, threshold=1.92, optimizer="lbfgsb")
        out[method] = {round(r["grid_value"], 6): r["objective_value"] for r in rows}
    exact = {a: min(1.0 + a ** 2, (a - 2.0) ** 2) for a in grid["above"]}
    found = all(out["continuation"][a] <= exact[a] + 1e-3 for a in grid["above"])
    legacy_fails = any(out["legacy"][a] > exact[a] + 0.5 for a in grid["above"])
    return {"legacy": out["legacy"], "continuation": out["continuation"], "exact_profile": exact,
            "continuation_finds_valley": bool(found), "legacy_misses_valley": bool(legacy_fails)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoothing-width", type=int, default=2, help="kernel sd in time steps for check 3")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    iid = coverage_run(args.reps, args.sigma, args.seed)
    smooth = coverage_run(args.reps, args.sigma, args.seed + 1, smoothing_width=args.smoothing_width)
    valley = valley_check()
    checks = {
        "sigma_recovered": abs(iid["sigma_hat_bias_corrected_mean"] - args.sigma) / args.sigma < 0.05,
        "coverage_95": 0.92 <= iid["coverage_plain"] <= 0.98,
        "gp_smoothed_autocorrelation_improves_coverage":
            abs(smooth["coverage_autocorrelation"] - 0.95) < abs(smooth["coverage_plain"] - 0.95),
        "profile_valley_found": valley["continuation_finds_valley"] and valley["legacy_misses_valley"],
    }
    result = {"iid": iid, "gp_smoothed": smooth, "valley": valley, "checks": checks, "all_passed": all(checks.values())}
    (out / "lk1_entry_checks.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    lines = ["# LK-1 entry checks", "", "| check | result | passed |", "|---|---|---|",
             f"| σ recovered | σ̂ mean {iid['sigma_hat_mean']:.4f} (bias-corrected {iid['sigma_hat_bias_corrected_mean']:.4f}) vs σ {args.sigma} | {checks['sigma_recovered']} |",
             f"| coverage (iid) | {iid['coverage_plain']:.3f} over {args.reps} reps × {iid['p']} parameters | {checks['coverage_95']} |",
             f"| GP-smoothed (N36) | plain {smooth['coverage_plain']:.3f}, autocorrelation n_eff {smooth['coverage_autocorrelation']:.3f} (ρ̄ {smooth['rho_mean']:.2f}) | {checks['gp_smoothed_autocorrelation_improves_coverage']} |",
             f"| profile valley | legacy {valley['legacy']}, continuation {valley['continuation']}, exact {valley['exact_profile']} | {checks['profile_valley_found']} |"]
    (out / "lk1_entry_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
