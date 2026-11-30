"""LK-2 entry checks on a small model (ROADMAP LK-2 ENTRY CHECK): simulation-based calibration, clean NUTS
diagnostics, agreement with the LK-1 profile intervals.

The model is the closed-form relaxation of scripts/analysis/lk1_entry_checks.py (three series, θ = (ln A_s, ln B_s),
42 log fold changes), wrapped in networkmodel.bayes.PosteriorSpec, so the NumPyro model, the NUTS settings and the
diagnostics are the ones a networkmodel run uses (networkmodel.bayes):

1. SBC (Talts et al. 2018): R replicates; θ*, σ* drawn from the prior, data drawn from the likelihood; one NUTS chain
   per replicate; the rank of each θ*_j and σ* among L thinned posterior draws; uniformity per parameter by a χ² test
   over 10 bins (p > 0.01 for every parameter passes) and the largest ECDF deviation.
2. Diagnostics: one dataset, 4 chains: split R-hat < 1.01, bulk ESS > 400, no divergence.
3. Agreement with LK-1: with wide priors (width × 3), the posterior 95 % interval of each ln θ_j against its profile
   likelihood-ratio interval (χ²(1, 0.95)/2 threshold, σ profiled): their overlap (intersection over union) ≥ 0.8.

Usage: pixi run python scripts/analysis/lk2_sbc.py --out <folder> [--reps 100] [--seed 0]
Writes <out>/lk2_entry_checks.json and .md; exit code 0 if every check passes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CHI2_95 = 3.841458820694124


def _model_parts():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    t = jnp.asarray([0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 15.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0])
    true_ln = np.log(np.array([[0.02, 0.01], [0.15, 0.05], [0.004, 0.008]])).ravel()

    def predict(theta):
        th = jnp.reshape(theta, (3, 2))
        A, B = th[:, 0:1], th[:, 1:2]
        R = A / B + (1.0 - A / B) * jnp.exp(-B * t[None, :])
        return {"mrna": jnp.ravel(R)}

    return predict, true_ln, int(t.size) * 3


def make_spec(width: float = 0.5, sigma_delta: float = 0.1, z=None):
    from networkmodel.bayes import PosteriorSpec

    predict, true_ln, n = _model_parts()
    names = [f"{k}[s{s}]" for s in range(3) for k in ("A", "B")]
    rows = {"mrna": {"index": np.arange(n), "z": np.zeros(n) if z is None else np.asarray(z), "w": np.ones(n),
                     "n": n, "sum_log_w": 0.0}}
    return PosteriorSpec(names=names, group=["A" if "A" in nm else "B" for nm in names],
                         family=["lognormal"] * 6, center=np.exp(true_ln), width=np.full(6, width),
                         lower=np.full(6, 1e-5), upper=np.full(6, 10.0), free=np.ones(6, bool),
                         values=np.exp(true_ln), rows=rows, predict=predict, noise_delta={"mrna": sigma_delta},
                         sigma_prior_sd=0.5)


def sbc(reps: int, seed: int, warmup: int, samples: int, thin: int) -> dict:
    from scipy.stats import chisquare

    from networkmodel.bayes import prior_draws, run_chain

    spec = make_spec()
    ranks = {nm: [] for nm in spec.names + ["sigma[mrna]"]}
    divs = 0
    for r in range(reps):
        d = prior_draws(spec, 1, seed + r)
        z = {"mrna": d["z_obs[mrna]"][0]}
        res = run_chain(spec, z, seed=seed + 50_000 + r, warmup=warmup, samples=samples)
        divs += res["divergences"]
        th = res["samples"]["theta"][::thin]
        for j, nm in enumerate(spec.names):
            ranks[nm].append(int(np.sum(th[:, j] < d["theta"][0, j])))
        ranks["sigma[mrna]"].append(int(np.sum(res["samples"]["ln_sigma[mrna]"][::thin] < d["ln_sigma[mrna]"][0])))
    L = samples // thin
    out = {}
    for nm, rk in ranks.items():
        hist = np.histogram(rk, bins=10, range=(0, L + 1))[0]
        ecdf = np.sort(np.asarray(rk) / (L + 1))
        dev = float(np.max(np.abs(ecdf - (np.arange(1, len(rk) + 1) / len(rk)))))
        out[nm] = {"chi2_p": float(chisquare(hist).pvalue), "ecdf_max_dev": dev, "hist": hist.tolist()}
    return {"reps": reps, "L": L, "divergences_total": int(divs), "per_parameter": out,
            "passed": bool(all(v["chi2_p"] > 0.01 for v in out.values()))}


def diagnostics_check(seed: int, warmup: int, samples: int) -> dict:
    from networkmodel.bayes import diagnostics, prior_draws, run_chain

    spec = make_spec()
    d = prior_draws(spec, 1, seed)
    z = {"mrna": d["z_obs[mrna]"][0]}
    chains = [run_chain(spec, z, seed=seed + 100 + c, warmup=warmup, samples=samples) for c in range(4)]
    summ = diagnostics(chains, spec, prior_draws(spec, 2000, seed + 7))
    div = [c["divergences"] for c in chains]
    ok = bool(summ["rhat"].max() < 1.01 and summ["ess"].min() > 400 and sum(div) == 0)
    return {"max_rhat": float(summ["rhat"].max()), "min_ess": float(summ["ess"].min()), "divergences": div,
            "passed": ok, "contraction": dict(zip(summ["parameter"], summ["contraction"]))}


def agreement_check(seed: int, warmup: int, samples: int) -> dict:
    import jax.numpy as jnp

    from networkmodel.backend import log_fc_gaussian_nll
    from networkmodel.bayes import prior_draws, run_chain
    from networkmodel.optimizers import minimize_bounded

    spec0 = make_spec()
    d = prior_draws(spec0, 1, seed)
    z = d["z_obs[mrna]"][0]
    spec = make_spec(width=1.5, z=z)  # wide priors (× 3)
    chains = [run_chain(spec, {"mrna": z}, seed=seed + 200 + c, warmup=warmup, samples=samples) for c in range(2)]
    ln_th = np.log(np.concatenate([c["samples"]["theta"] for c in chains]))
    predict = spec.predict
    rows = spec.rows

    def nll(x):  # x = ln θ
        return log_fc_gaussian_nll({"mrna": (predict(jnp.exp(x))["mrna"], None, None)}, rows)[0]

    lo, hi = np.log(spec.lower), np.log(spec.upper)
    best = minimize_bounded(nll, np.log(spec.center), lo, hi, optimizer="lbfgsb", diagnostics=False)
    f0, xh = float(best.final_objective), best.theta
    out = {}
    for j, nm in enumerate(spec.names):
        def prof(v):
            x = xh.copy()
            x[j] = v
            m = np.zeros(6, bool)
            m[j] = True
            return float(minimize_bounded(nll, x, lo, hi, optimizer="lbfgsb", fixed_mask=m, fixed_values=x,
                                          diagnostics=False).final_objective) - f0

        def edge(direction):
            step, v, last = 0.05, xh[j], xh[j]
            while abs(v - xh[j]) < 6.0:
                v = v + direction * step
                if prof(v) >= CHI2_95 / 2:
                    a, b = last, v  # bisection between the last point inside and the first outside
                    for _ in range(30):
                        c = 0.5 * (a + b)
                        a, b = (c, b) if prof(c) < CHI2_95 / 2 else (a, c)
                    return 0.5 * (a + b)
                last = v
            return v

        pl, pu = edge(-1.0), edge(1.0)
        ql, qu = np.quantile(ln_th[:, j], [0.025, 0.975])
        inter = max(0.0, min(pu, qu) - max(pl, ql))
        union = max(pu, qu) - min(pl, ql)
        out[nm] = {"profile": [pl, pu], "posterior": [float(ql), float(qu)], "iou": inter / union if union else 0.0}
    return {"per_parameter": out, "passed": bool(all(v["iou"] >= 0.8 for v in out.values()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--thin", type=int, default=10)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"sbc": sbc(args.reps, args.seed, args.warmup, args.samples, args.thin),
           "diagnostics": diagnostics_check(args.seed + 1, args.warmup, args.samples),
           "lk1_agreement": agreement_check(args.seed + 2, args.warmup, args.samples)}
    res["all_passed"] = bool(all(v["passed"] for v in res.values() if isinstance(v, dict)))
    (out / "lk2_entry_checks.json").write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    lines = ["# LK-2 entry checks", "", "| check | result | passed |", "|---|---|---|",
             f"| SBC ({args.reps} reps, L = {res['sbc']['L']}) | min χ² p = "
             f"{min(v['chi2_p'] for v in res['sbc']['per_parameter'].values()):.3f}; divergences "
             f"{res['sbc']['divergences_total']} | {res['sbc']['passed']} |",
             f"| diagnostics (4 chains) | max R-hat {res['diagnostics']['max_rhat']:.4f}, min ESS "
             f"{res['diagnostics']['min_ess']:.0f}, divergences {res['diagnostics']['divergences']} | "
             f"{res['diagnostics']['passed']} |",
             f"| agreement with LK-1 profiles | min IoU "
             f"{min(v['iou'] for v in res['lk1_agreement']['per_parameter'].values()):.2f} | "
             f"{res['lk1_agreement']['passed']} |"]
    (out / "lk2_entry_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
