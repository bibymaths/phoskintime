"""Bayesian fitting with NUTS (LK-2): the LK-1 likelihood and the run's priors, hierarchical pooling, contraction.

Model (one PosteriorSpec, whatever produces the predictions):

- Parameters, on the log scale (every rate and scale is positive):
  - "lognormal" prior rows (the run's priors_resolved.csv: centre c_j, width w_j): ln θ_j = ln c_j + w_j·z_j,
    z_j ~ N(0, 1) (non-centred);
  - "flat" rows (tf_scale, the fitted λ): ln θ_j ~ Uniform(ln lower_j, ln upper_j) (log-uniform in the design box);
  - pooled groups (``pooling``; "full hierarchical pooling", non-centred): μ_g ~ N(mean_j ln c_j, mean_j w_j),
    τ_g ~ HalfNormal(tau_scale) (weakly informative, DECISIONS_S5 2b), ln θ_j = μ_g + τ_g·z_j, z_j ~ N(0, 1);
  - fixed parameters (no data influence, N24; a degenerate box) keep their value.
  Other prior families are refused (NotImplementedError naming the parameter).
- Noise: ln σ_m ~ N(ln δ_m, sigma_prior_sd) per modality (δ_m = noise_delta_<m>; the DYNESTYX memo's
  log σ ~ N(log σ̂, 1) with the per-modality δ as centre).
- Likelihood (LK-1 log_fc_gaussian): z_r = ln obs_r ~ N(ln pred_r(θ), σ_m² / w_r) over the likelihood rows
  (networkmodel.backend.likelihood_rows: baseline rows with obs = 1 left out).

NUTS: numpyro (already a dependency; the deterministic Bayesian route of the DYNESTYX memo, which keeps dynestyx out of
the default environment), dense mass matrix, target_accept 0.9, initialised at the MAP when given. Several chains run
in spawned worker processes for the network model (each rebuilds the objective from the run's payload, XLA/BLAS
limited to one thread), sequentially for small models.

Diagnostics per parameter: split R-hat, bulk ESS, divergences per chain. Identifiability: posterior contraction of
ln θ_j, c_j = 1 − Var_post / Var_prior (prior variance from prior draws of the same model), with the bands of the
DYNESTYX memo: > 0.9 data-determined, 0.5–0.9 partly determined, 0.2–0.5 weakly determined, < 0.2 prior-dominated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

CONTRACTION_BANDS = ((0.9, "data-determined"), (0.5, "partly determined"), (0.2, "weakly determined"),
                     (-np.inf, "prior-dominated"))
SUPPORTED_FAMILIES = ("lognormal", "flat")


def contraction_label(c: float) -> str:
    """Return the identifiability label of a posterior contraction value (``CONTRACTION_BANDS``).

    Args:
        c (float): Contraction 1 − Var_post / Var_prior.

    Returns:
        str: "data-determined" (> 0.9), "partly determined" (> 0.5), "weakly determined" (> 0.2), "prior-dominated",
            or "not assessed" when ``c`` is not finite.
    """
    if not np.isfinite(c):
        return "not assessed"
    for lim, label in CONTRACTION_BANDS:
        if c > lim:
            return label
    return CONTRACTION_BANDS[-1][1]


@dataclass
class PosteriorSpec:
    """Everything the NumPyro model needs. ``predict(theta_physical) -> {modality: pred over all loss rows}``.

    Arrays are converted to float64 (``free`` to bool) after construction.

    Attributes:
        names (list): Parameter names.
        group (list): Parameter group per parameter.
        family (list): Prior family per parameter ("lognormal" or "flat" for free parameters).
        center (np.ndarray): Lognormal prior centre c_j (physical).
        width (np.ndarray): Lognormal prior width w_j (ln scale).
        lower (np.ndarray): Physical lower bounds.
        upper (np.ndarray): Physical upper bounds.
        free (np.ndarray): Bool mask of the sampled parameters.
        values (np.ndarray): Physical values (the fixed ones are used as they are).
        rows (dict): Likelihood rows per modality (backend.likelihood_rows).
        predict (Callable): Physical θ -> predictions per modality over all loss rows.
        noise_delta (dict): δ_m per modality, the centre of the ln σ_m prior.
        sigma_prior_sd (float): Sd of the ln σ_m prior.
        pooling (tuple): Groups to pool hierarchically.
        tau_scale (float): Scale of the HalfNormal prior on τ_g.
        meta (dict): Free-form metadata.

    Raises:
        NotImplementedError: A free parameter has a prior family not in ``SUPPORTED_FAMILIES``.
    """
    names: list
    group: list
    family: list
    center: np.ndarray
    width: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    free: np.ndarray
    values: np.ndarray  # physical values (the fixed ones are used as they are)
    rows: dict  # likelihood rows per modality (backend.likelihood_rows)
    predict: Callable
    noise_delta: dict
    sigma_prior_sd: float = 1.0
    pooling: tuple = ()
    tau_scale: float = 1.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for k in ("center", "width", "lower", "upper", "values"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.float64))
        self.free = np.asarray(self.free, dtype=bool)
        for j in np.flatnonzero(self.free):
            if self.family[j] not in SUPPORTED_FAMILIES:
                raise NotImplementedError(f"LK-2: prior family {self.family[j]!r} of {self.names[j]} is not supported "
                                          f"(supported: {SUPPORTED_FAMILIES}); use priors_likelihood.toml")

    def pooled_groups(self) -> dict:
        """Return ``{group: [free indices]}`` of the pooled groups with at least two free lognormal members.

        Returns:
            dict: group -> list of free parameter indices.
        """
        out = {}
        for g in self.pooling:
            ks = [j for j in np.flatnonzero(self.free) if self.group[j] == g and self.family[j] == "lognormal"]
            if len(ks) >= 2:
                out[g] = ks
        return out


def numpyro_model(spec: PosteriorSpec, z_obs: dict | None = None):
    """The NumPyro model (see the module docstring). ``z_obs`` None: prior predictive (z sampled).

    Sample sites: ``mu[g]``, ``tau[g]``, ``z[g]`` per pooled group; ``z`` (independent lognormal rows); ``u`` (flat
    rows, ln θ); deterministic ``theta`` (physical); ``ln_sigma[m]`` and ``z_obs[m]`` per modality. Predictions are
    floored at ``FC_FLOOR`` before the log.

    Args:
        spec (PosteriorSpec): The model specification.
        z_obs (dict | None): Observed ln values per modality, or None to sample them.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    from networkmodel.baselines import FC_FLOOR

    pooled = spec.pooled_groups()
    in_pool = {j for ks in pooled.values() for j in ks}
    ln_theta = jnp.log(jnp.asarray(spec.values))
    for g, ks in pooled.items():
        mu0 = float(np.mean(np.log(spec.center[ks])))
        s_mu = float(np.mean(spec.width[ks]))
        mu = numpyro.sample(f"mu[{g}]", dist.Normal(mu0, s_mu))
        tau = numpyro.sample(f"tau[{g}]", dist.HalfNormal(spec.tau_scale))
        z = numpyro.sample(f"z[{g}]", dist.Normal(0.0, 1.0).expand([len(ks)]).to_event(1))
        ln_theta = ln_theta.at[jnp.asarray(ks)].set(mu + tau * z)
    ind = [j for j in np.flatnonzero(spec.free) if j not in in_pool]
    logn = [j for j in ind if spec.family[j] == "lognormal"]
    flat = [j for j in ind if spec.family[j] == "flat"]
    if logn:
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([len(logn)]).to_event(1))
        ln_theta = ln_theta.at[jnp.asarray(logn)].set(jnp.log(spec.center[logn]) + spec.width[logn] * z)
    if flat:
        u = numpyro.sample("u", dist.Uniform(np.log(spec.lower[flat]), np.log(spec.upper[flat])).to_event(1))
        ln_theta = ln_theta.at[jnp.asarray(flat)].set(u)
    theta = numpyro.deterministic("theta", jnp.exp(ln_theta))
    preds = spec.predict(theta)
    for m, r in spec.rows.items():
        ln_sigma = numpyro.sample(f"ln_sigma[{m}]", dist.Normal(math.log(spec.noise_delta[m]), spec.sigma_prior_sd))
        pred = preds[m][jnp.asarray(r["index"])]
        loc = jnp.log(jnp.maximum(pred, FC_FLOOR))
        scale = jnp.exp(ln_sigma) / jnp.sqrt(jnp.asarray(r["w"]))
        numpyro.sample(f"z_obs[{m}]", dist.Normal(loc, scale).to_event(1),
                       obs=None if z_obs is None else jnp.asarray(z_obs[m]))


def init_values(spec: PosteriorSpec, theta_physical, sigma: dict | None = None) -> dict:
    """Return latent values that reproduce ``theta_physical`` (e.g. the MAP) and σ, for numpyro.infer.init_to_value.

    θ is clipped to the bounds first. Pooled groups start at μ = mean and τ = max(sd, 0.1) of their ln θ; flat rows
    are kept 1e-9 inside their ln bounds; σ_m defaults to δ_m (floored at 1e-12 before the log).

    Args:
        spec (PosteriorSpec): The model specification.
        theta_physical (array-like): Physical parameter values.
        sigma (dict | None): σ per modality.

    Returns:
        dict: Sample-site name -> initial value.
    """
    th = np.asarray(theta_physical, dtype=float)
    ln = np.log(np.clip(th, spec.lower, spec.upper))
    pooled = spec.pooled_groups()
    in_pool = {j for ks in pooled.values() for j in ks}
    out = {}
    for g, ks in pooled.items():
        mu, tau = float(np.mean(ln[ks])), max(float(np.std(ln[ks])), 0.1)
        out[f"mu[{g}]"], out[f"tau[{g}]"], out[f"z[{g}]"] = mu, tau, (ln[ks] - mu) / tau
    ind = [j for j in np.flatnonzero(spec.free) if j not in in_pool]
    logn = [j for j in ind if spec.family[j] == "lognormal"]
    flat = [j for j in ind if spec.family[j] == "flat"]
    if logn:
        out["z"] = (ln[logn] - np.log(spec.center[logn])) / spec.width[logn]
    if flat:
        out["u"] = np.clip(ln[flat], np.log(spec.lower[flat]) + 1e-9, np.log(spec.upper[flat]) - 1e-9)
    for m in spec.rows:
        s = (sigma or {}).get(m, spec.noise_delta[m])
        out[f"ln_sigma[{m}]"] = math.log(max(float(s), 1e-12))
    return out


def run_chain(spec: PosteriorSpec, z_obs: dict, *, seed: int, warmup: int, samples: int, init: dict | None = None,
              target_accept: float = 0.9, dense_mass: bool = True, max_tree_depth: int = 10, progress=False) -> dict:
    """Run one NUTS chain.

    Args:
        spec (PosteriorSpec): The model specification.
        z_obs (dict): Observed ln values per modality (`observed_z`).
        seed (int): PRNG seed.
        warmup (int): Warm-up iterations.
        samples (int): Kept draws.
        init (dict | None): Initial latent values (`init_values`); without them numpyro's ``init_to_median``.
        target_accept (float): Target acceptance probability.
        dense_mass (bool): Dense mass matrix.
        max_tree_depth (int): Maximum NUTS tree depth.
        progress (bool): Show numpyro's progress bar.

    Returns:
        dict: ``samples`` (site -> array of shape ``(samples, ...)``), ``divergences`` (int), ``num_steps`` (array)
            and ``accept_prob`` (mean).
    """
    import jax
    from numpyro.infer import MCMC, NUTS, init_to_value

    kernel = NUTS(numpyro_model, target_accept_prob=target_accept, dense_mass=dense_mass,
                  max_tree_depth=max_tree_depth,
                  init_strategy=init_to_value(values=init) if init else __import__(
                      "numpyro.infer", fromlist=["x"]).init_to_median())
    mcmc = MCMC(kernel, num_warmup=int(warmup), num_samples=int(samples), num_chains=1, progress_bar=progress)
    mcmc.run(jax.random.PRNGKey(int(seed)), spec, z_obs, extra_fields=("diverging", "num_steps", "accept_prob"))
    ex = mcmc.get_extra_fields()
    return {"samples": {k: np.asarray(v) for k, v in mcmc.get_samples().items()},
            "divergences": int(np.sum(np.asarray(ex["diverging"]))), "num_steps": np.asarray(ex["num_steps"]),
            "accept_prob": float(np.mean(np.asarray(ex["accept_prob"])))}


def prior_draws(spec: PosteriorSpec, n: int, seed: int) -> dict:
    """Draw every site from the prior (prior predictive), for contraction and SBC.

    Args:
        spec (PosteriorSpec): The model specification.
        n (int): Number of draws.
        seed (int): PRNG seed.

    Returns:
        dict: Site name -> array of draws.
    """
    import jax
    from numpyro.infer import Predictive

    pred = Predictive(numpyro_model, num_samples=int(n))
    return {k: np.asarray(v) for k, v in pred(jax.random.PRNGKey(int(seed)), spec, None).items()}


def diagnostics(chains: list[dict], spec: PosteriorSpec, prior: dict | None = None) -> "pd.DataFrame":
    """Summarise the chains per parameter.

    Per parameter (free θ_j, σ_m, μ_g, τ_g): posterior mean, sd, 2.5/50/97.5 % quantiles, split R-hat and bulk ESS
    over the chains (numpyro.diagnostics), and for θ_j the contraction of ln θ_j with its label. θ_j is summarised on
    the physical scale; σ_m and μ_g are reported as ``sigma[m]`` and ``exp_mu[g]`` (exponentiated); τ_g as sampled.
    R-hat and ESS of the hyperparameters are computed on the sampled scale.

    Args:
        chains (list[dict]): Results of `run_chain`.
        spec (PosteriorSpec): The model specification.
        prior (dict | None): `prior_draws` output; without it the contraction is NaN ("not assessed").

    Returns:
        pd.DataFrame: Columns parameter, group, mean, sd, q2.5, median, q97.5, rhat, ess, contraction,
            identifiability.
    """
    import pandas as pd
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    def stack(site):
        return np.stack([c["samples"][site] for c in chains])  # [chains, draws, ...]

    rows = []
    th = stack("theta")  # [chains, draws, p]
    pv = None if prior is None else np.log(prior["theta"]).var(axis=0)
    for j in np.flatnonzero(spec.free):
        x = th[:, :, j]
        lx = np.log(x)
        c = 1.0 - lx.var() / pv[j] if pv is not None and pv[j] > 0 else float("nan")
        rows.append({"parameter": spec.names[j], "group": spec.group[j], "mean": float(x.mean()),
                     "sd": float(x.std()), "q2.5": float(np.quantile(x, 0.025)), "median": float(np.median(x)),
                     "q97.5": float(np.quantile(x, 0.975)), "rhat": float(split_gelman_rubin(x)),
                     "ess": float(effective_sample_size(x)), "contraction": float(c),
                     "identifiability": contraction_label(c)})
    for site in sorted(k for k in chains[0]["samples"] if k.startswith(("ln_sigma[", "mu[", "tau[")) and
                       np.ndim(chains[0]["samples"][k]) == 1):
        x = stack(site)
        val = np.exp(x) if site.startswith(("ln_sigma[", "mu[")) else x
        name = site.replace("ln_sigma", "sigma").replace("mu[", "exp_mu[")
        rows.append({"parameter": name, "group": "hyper", "mean": float(val.mean()), "sd": float(val.std()),
                     "q2.5": float(np.quantile(val, 0.025)), "median": float(np.median(val)),
                     "q97.5": float(np.quantile(val, 0.975)), "rhat": float(split_gelman_rubin(x)),
                     "ess": float(effective_sample_size(x)), "contraction": float("nan"),
                     "identifiability": ""})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# the network model
# ----------------------------------------------------------------------------------------------------------------------
def _to_raw_jax(y):
    """Return raw θ from physical values (JAX): ln in log mode, the inverse softplus otherwise."""
    import jax.numpy as jnp

    from networkmodel import parameterisation as P

    return jnp.log(y) if P.is_log() else y + jnp.log(-jnp.expm1(-y))


def network_spec(problem, prior, *, noise_delta: dict, pooling=(), tau_scale: float = 1.0,
                 sigma_prior_sd: float = 1.0, theta_raw=None) -> PosteriorSpec:
    """Build the PosteriorSpec of a networkmodel run.

    ``problem`` = its GlobalODEScalarObjective (observation model log_fc_gaussian), ``prior`` = its Prior
    (priors_resolved.csv; lognormal or flat rows, no fitted hyperparameters). The forward model is the fit's own: the
    trajectory of make_simple_objective and backend.predict_observables. Free parameters have ``upper > lower`` and
    are not marked ``fixed`` in the prior rows; without a prior every parameter is "flat".

    Args:
        problem (GlobalODEScalarObjective): The run's GlobalODEScalarObjective.
        prior (Prior): The run's Prior, or None.
        noise_delta (dict): δ_m per modality.
        pooling (Iterable[str]): Groups to pool.
        tau_scale (float): Scale of the HalfNormal prior on τ_g.
        sigma_prior_sd (float): Sd of the ln σ_m prior.
        theta_raw (array-like | None): Raw parameter vector for ``values`` (default: the lower bounds).

    Returns:
        PosteriorSpec: The specification.

    Raises:
        ValueError: The observation model is not log_fc_gaussian.
        NotImplementedError: The prior has fitted hyperparameters.
    """
    import jax.numpy as jnp

    from networkmodel import parameterisation as P
    from networkmodel.backend import likelihood_rows, predict_observables

    if str(getattr(problem.sys, "observation_model", "linear_fc_mse")) != "log_fc_gaussian":
        raise ValueError("LK-2 needs observation_model = 'log_fc_gaussian' (the likelihood the posterior uses).")
    if prior is not None and prior.n_hyper:
        raise NotImplementedError("LK-2: priors with fitted hyperparameters (pooling fixed_tau) are not supported; "
                                  "pooling is set by the Bayesian model itself (bayes_pooling).")
    # the model block: prior hyperparameters and the estimated σ_m (networkmodel.noise) sit on the tail of θ; LK-2
    # samples ln σ_m itself (same prior)
    n = prior.n if prior is not None else max(int(sl.stop) for sl in problem.slices.values())
    lo = np.asarray(P.to_physical_np(problem.xl[:n]), dtype=float)
    hi = np.asarray(P.to_physical_np(problem.xu[:n]), dtype=float)
    rows = prior.rows if prior is not None else [{"parameter": f"p{j}", "group": "", "family": "flat",
                                                   "center": np.nan, "width": np.nan} for j in range(n)]
    theta0 = np.asarray(P.to_physical_np(problem.xl[:n] if theta_raw is None else np.asarray(theta_raw)[:n]))
    free = (hi > lo) & ~np.array([bool(r.get("fixed", False)) for r in rows])
    traj = problem.trajectory_fn()
    lam = {"protein": problem.lambdas.get("protein", 1.0), "rna": problem.lambdas.get("rna", 1.0),
           "phospho": problem.lambdas.get("phospho", 1.0)}
    lik = likelihood_rows(problem.loss_data, problem.data_mode, lam)

    def predict(theta_phys):
        _, Y = traj(_to_raw_jax(jnp.asarray(theta_phys)))
        return {m: p for m, (p, _o, _w) in
                predict_observables(Y, problem.loss_data, problem.data_mode, networkmodel_layout=True).items()}

    return PosteriorSpec(names=[r["parameter"] for r in rows], group=[r["group"] for r in rows],
                         family=[r["family"] for r in rows], center=[r["center"] for r in rows],
                         width=[r["width"] for r in rows], lower=lo, upper=hi, free=free, values=theta0, rows=lik,
                         predict=predict, noise_delta=dict(noise_delta), sigma_prior_sd=sigma_prior_sd,
                         pooling=tuple(pooling), tau_scale=tau_scale)


def observed_z(spec: PosteriorSpec) -> dict:
    """Return the observed ln values ``z`` of the likelihood rows per modality.

    Args:
        spec (PosteriorSpec): The model specification.

    Returns:
        dict: modality -> float array.
    """
    return {m: np.asarray(r["z"], dtype=float) for m, r in spec.rows.items()}
