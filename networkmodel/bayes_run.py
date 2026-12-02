"""LK-2 posterior of a networkmodel run: NUTS chains in spawned worker processes, outputs and diagnostics.

``run_posterior(run_dir, out_dir, ...)``: every worker rebuilds the run's problem from its model specification
(networkmodel.problem.load_problem, prior on; the rebuilt objective at θ̂ is checked against the fit's), builds the
PosteriorSpec (networkmodel.bayes network_spec) and runs one chain from the MAP (θ̂ of model_spec/). Threads are limited
as for the multistart workers.
Writes to ``out_dir``:

- posterior_samples.csv: θ (physical) of the free parameters, ln σ_m and the pooled μ, τ per draw and chain;
- posterior_summary.csv: per parameter mean, sd, quantiles, split R-hat, bulk ESS, contraction, identifiability band;
- posterior_diagnostics.json: divergences per chain, mean acceptance, steps, settings, max R-hat, min ESS, and
  "clean" (R-hat < 1.01, ESS > 400, no divergence).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

_SPEC = None


def _pooling_groups(mode: str, names_groups) -> tuple:
    """Return the groups to pool for ``bayes_pooling`` mode: none, ``("c_k",)``, or every prior group except
    ``tf_scale``, ``lambda_kin`` and ``lambda_tf`` (any other mode).
    """
    if mode == "none":
        return ()
    if mode == "c_k":
        return ("c_k",)
    return tuple(sorted({g for g in names_groups if g not in ("tf_scale", "lambda_kin", "lambda_tf")}))


def _build(run_dir: str, settings: dict):
    """Rebuild the run's problem from its model specification (prior on, float64) and return
    ``(spec, theta_map, problem)``.

    ``theta_map`` is the physical value of θ̂ for the spec's parameters.
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    from networkmodel import parameterisation as P
    from networkmodel.bayes import network_spec
    from networkmodel.problem import ModelSpecError, load_problem

    problem_def = load_problem(run_dir)  # P2: the rebuilt objective at θ̂ equals the fit's
    if problem_def.theta_hat is None:
        raise ModelSpecError(f"{run_dir}: the fit has not finished (no model_spec/theta_hat.npy)")
    problem = problem_def.objective_problem()
    prior = problem.prior
    theta_hat = np.asarray(problem_def.theta_hat)
    groups = [r["group"] for r in prior.rows] if prior is not None else []
    spec = network_spec(problem, prior, noise_delta=settings["noise_delta"],
                        pooling=_pooling_groups(settings["pooling"], groups), tau_scale=settings["tau_scale"],
                        sigma_prior_sd=settings["sigma_prior_sd"], theta_raw=theta_hat)
    theta_map = np.asarray(P.to_physical_np(theta_hat[:len(spec.names)]), dtype=float)
    return spec, theta_map, problem


def _init_worker(run_dir: str, settings: dict, config_path: str | None):
    """Worker initializer: set the run's config (if given) and store `_build`'s result in the module global."""
    global _SPEC
    if config_path:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = config_path
    _SPEC = _build(run_dir, settings)


def _chain(args):
    """Run one chain ``(chain_id, seed, settings, sigma_map)`` from the MAP in a worker; returns `run_chain`'s result
    with ``chain`` added.
    """
    from networkmodel.bayes import init_values, observed_z, run_chain

    chain_id, seed, settings, sigma_map = args
    spec, theta_map, _ = _SPEC
    res = run_chain(spec, observed_z(spec), seed=seed, warmup=settings["warmup"], samples=settings["samples"],
                    init=init_values(spec, theta_map, sigma_map), target_accept=settings["target_accept"],
                    max_tree_depth=settings["max_tree_depth"])
    res["chain"] = chain_id
    return res


def run_posterior(run_dir, out_dir, *, chains: int = 4, warmup: int = 1000, samples: int = 1000, seed: int = 0,
                  pooling: str = "none", tau_scale: float = 1.0, sigma_prior_sd: float = 1.0,
                  noise_delta: dict | None = None, target_accept: float = 0.9, max_tree_depth: int = 10,
                  sigma_map: dict | None = None, prior_draw_count: int = 2000, processes: bool = True) -> dict:
    """Run the chains, write the outputs (see the module docstring) and return the summary and diagnostics.

    With ``processes`` and more than one chain, each chain runs in a spawned worker process (thread limit 1); otherwise
    the chains run one after another in this process. Chain c uses seed ``seed + c``; prior draws use
    ``seed + 10000``.

    Args:
        run_dir (str | Path): The run folder (its ``model_spec/``).
        out_dir (str | Path): Output folder (created).
        chains (int): Number of chains.
        warmup (int): Warm-up iterations per chain.
        samples (int): Kept draws per chain.
        seed (int): Base seed.
        pooling (str): "none", "c_k", or any other value to pool every prior group except tf_scale and the λ.
        tau_scale (float): Scale of the HalfNormal prior on τ_g.
        sigma_prior_sd (float): Sd of the ln σ_m prior.
        noise_delta (dict | None): δ_m per modality.
        target_accept (float): NUTS target acceptance probability.
        max_tree_depth (int): Maximum NUTS tree depth.
        sigma_map (dict | None): Initial σ per modality.
        prior_draw_count (int): Prior draws for the contraction.
        processes (bool): Run chains in worker processes.

    Returns:
        dict: ``summary`` (pd.DataFrame, as posterior_summary.csv) and ``diagnostics`` (dict, as
            posterior_diagnostics.json).
    """
    import pandas as pd

    from networkmodel.bayes import diagnostics, prior_draws
    from networkmodel.multistart_workers import thread_limited_env

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = {"warmup": int(warmup), "samples": int(samples), "pooling": pooling, "tau_scale": float(tau_scale),
                "sigma_prior_sd": float(sigma_prior_sd), "noise_delta": dict(noise_delta or {}),
                "target_accept": float(target_accept), "max_tree_depth": int(max_tree_depth)}
    tasks = [(c, int(seed) + c, settings, sigma_map) for c in range(int(chains))]
    config_path = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    if processes and chains > 1:
        ctx = mp.get_context("spawn")
        with thread_limited_env(1):
            pool = ctx.Pool(processes=int(chains), initializer=_init_worker,
                            initargs=(str(run_dir), settings, config_path))
        try:
            results = pool.map(_chain, tasks, chunksize=1)
        finally:
            pool.close()
            pool.join()
        spec = _build(str(run_dir), settings)[0]
    else:
        _init_worker(str(run_dir), settings, config_path)
        results = [_chain(t) for t in tasks]
        spec = _SPEC[0]
    prior = prior_draws(spec, prior_draw_count, seed + 10_000)
    summary = diagnostics(results, spec, prior)
    summary.to_csv(out / "posterior_summary.csv", index=False)
    frames = []
    for r in results:
        th = r["samples"]["theta"]
        d = pd.DataFrame(th[:, spec.free], columns=[n for n, f in zip(spec.names, spec.free) if f])
        for k, v in r["samples"].items():
            if k.startswith(("ln_sigma[", "mu[", "tau[")) and np.ndim(v) == 1:
                d[k] = v
        d.insert(0, "chain", r["chain"])
        frames.append(d)
    pd.concat(frames, ignore_index=True).to_csv(out / "posterior_samples.csv", index=False)
    rh, ess = float(summary["rhat"].max()), float(summary["ess"].min())
    div = [int(r["divergences"]) for r in results]
    diag = {"chains": int(chains), "warmup": int(warmup), "samples": int(samples), "seed": int(seed),
            "divergences": div, "accept_prob": [r["accept_prob"] for r in results],
            "mean_num_steps": [float(np.mean(r["num_steps"])) for r in results], "max_rhat": rh, "min_ess": ess,
            "clean": bool(rh < 1.01 and ess > 400 and sum(div) == 0), "settings": settings,
            "pooled_groups": list(spec.pooled_groups()),
            "likelihood": "z = ln obs ~ N(ln pred, sigma_m^2 / w), ln sigma_m ~ N(ln delta_m, sigma_prior_sd)",
            "contraction_bands": "> 0.9 data-determined, 0.5-0.9 partly, 0.2-0.5 weakly, < 0.2 prior-dominated"}
    (out / "posterior_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "diagnostics": diag}
