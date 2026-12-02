"""LK-2 (final phase): networkmodel.bayes — the NumPyro model (same likelihood and priors, non-centred pooling with a
half-normal τ), MAP initialisation, contraction labels; a short NUTS run on a toy model (gated: PHOSKINTIME_E2E=1)."""
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402


def _spec(pooling=(), family="lognormal"):
    from networkmodel.bayes import PosteriorSpec

    t = jnp.asarray([1.0, 2.0, 4.0, 8.0])

    def predict(theta):
        return {"mrna": jnp.ravel(1.0 + theta[0] * (1.0 - jnp.exp(-theta[1] * t)) + 0.0 * theta[2])}

    return PosteriorSpec(names=["k[a]", "k[b]", "s"], group=["k", "k", "s"], family=[family, family, "flat"],
                         center=[0.5, 0.2, np.nan], width=[0.5, 0.5, np.nan], lower=[1e-3, 1e-3, 0.1],
                         upper=[10.0, 10.0, 10.0], free=[True, True, True], values=[0.5, 0.2, 1.0],
                         rows={"mrna": {"index": np.arange(4), "z": np.zeros(4), "w": np.ones(4), "n": 4,
                                        "sum_log_w": 0.0}},
                         predict=predict, noise_delta={"mrna": 0.1}, pooling=tuple(pooling))


def test_unsupported_family_is_refused():
    with pytest.raises(NotImplementedError, match="normal"):
        _spec(family="normal")


def test_model_log_density_matches_the_lk1_likelihood_plus_priors():
    """log p(z, latents) of the NumPyro model = Gaussian log likelihood of ln FC (the LK-1 reducer at fixed σ) + the
    log densities of the latents."""
    from numpyro.infer.util import log_density

    from networkmodel.backend import log_fc_gaussian_nll
    from networkmodel.bayes import numpyro_model

    spec = _spec()
    z_obs = {"mrna": np.log(np.array([1.1, 1.2, 1.25, 1.3]))}
    params = {"z": jnp.asarray([0.3, -0.2]), "u": jnp.asarray([0.4]), "ln_sigma[mrna]": jnp.asarray(np.log(0.15))}
    lp, _ = log_density(numpyro_model, (spec, z_obs), {}, params)
    theta = np.array([0.5 * np.exp(0.5 * 0.3), 0.2 * np.exp(0.5 * -0.2), np.exp(0.4)])
    rows = dict(spec.rows)
    rows["mrna"] = dict(rows["mrna"], z=z_obs["mrna"])
    nll, _ = log_fc_gaussian_nll({"mrna": (spec.predict(jnp.asarray(theta))["mrna"], None, None)}, rows,
                                 noise_sigma="fixed", noise_delta={"mrna": 0.15})
    from scipy.stats import norm, uniform

    lat = norm.logpdf([0.3, -0.2]).sum() + uniform(np.log(0.1), np.log(100.0)).logpdf(0.4) + \
        norm(np.log(0.1), 1.0).logpdf(np.log(0.15))
    assert float(lp) == pytest.approx(-float(nll) + lat, rel=1e-10)


def test_pooled_groups_and_init_values_round_trip():
    from numpyro.handlers import condition, seed, trace

    from networkmodel.bayes import init_values, numpyro_model

    spec = _spec(pooling=("k",))
    assert spec.pooled_groups() == {"k": [0, 1]}
    target = np.array([0.8, 0.1, 2.0])
    init = init_values(spec, target, {"mrna": 0.2})
    tr = trace(seed(condition(numpyro_model, data=init), 0)).get_trace(spec, None)
    assert tr["tau[k]"]["fn"].__class__.__name__ == "HalfNormal"
    np.testing.assert_allclose(np.asarray(tr["theta"]["value"]), target, rtol=1e-10)


def test_contraction_labels():
    from networkmodel.bayes import contraction_label

    assert contraction_label(0.95) == "data-determined"
    assert contraction_label(0.6) == "partly determined"
    assert contraction_label(0.3) == "weakly determined"
    assert contraction_label(0.05) == "prior-dominated"
    assert contraction_label(float("nan")) == "not assessed"


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="NUTS run: set PHOSKINTIME_E2E=1")
def test_short_nuts_run_and_diagnostics():
    from networkmodel.bayes import diagnostics, prior_draws, run_chain

    spec = _spec(pooling=("k",))
    d = prior_draws(spec, 1, 0)
    z = {"mrna": d["z_obs[mrna]"][0]}
    chains = [run_chain(spec, z, seed=10 + c, warmup=300, samples=300) for c in range(2)]
    summ = diagnostics(chains, spec, prior_draws(spec, 500, 1))
    assert set(summ["parameter"]) >= {"k[a]", "k[b]", "s", "sigma[mrna]"}
    assert np.all(np.isfinite(summ["rhat"]))
