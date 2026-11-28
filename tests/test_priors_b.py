"""PRIOR-B (owner DECISIONS_M2 item 1): KinOpt β centre with a design-middle fallback for β ≤ 0 / missing, the
c_k pooling toggle (pooling = "partial": log c_k ~ N(μ, τ²) with μ, τ fitted hyperparameters on the tail of θ), and
priors_lognormal.toml as the shipped default (priors_legacy.toml unchanged)."""
import math
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["c_k[K0]", "c_k[K1]", "c_k[K2]", "A_i[P0]", "B_i[P0]", "C_i[P0]", "D_i[P0]", "Dp_i[P0_S1]", "E_i[P0]",
         "tf_scale"]
LO = np.array([1e-4, 1e-4, 1e-4, 2e-5, 1e-4, 3e-5, 1e-4, 1e-4, 1e-4, 0.5])
HI = np.array([11.0, 11.0, 11.0, 8.0, 0.6, 65.0, 9.2, 9.2, 9.2, 5.0])
BETA = {"K0": 0.3, "K1": -1.73}  # K1: β ≤ 0; K2: missing


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _lognormal(pooling="none", extra=""):
    from networkmodel.priors import load_spec, resolve

    spec = load_spec(ROOT / "priors_lognormal.toml")
    if pooling != "none":
        spec["group"]["c_k"]["pooling"] = pooling
    return resolve(spec, NAMES, LO, HI, kinopt_beta=BETA, pseudo_observation_weight=5.6e-4,
                   spec_path=ROOT / "priors_lognormal.toml")


def test_lognormal_file_is_the_shipped_default_and_legacy_stays():
    from networkmodel.priors import default_prior_file, resolve_prior_path

    assert default_prior_file().name == "priors_lognormal.toml"
    assert resolve_prior_path("").name == "priors_lognormal.toml"
    assert (ROOT / "priors_legacy.toml").is_file()
    import tomllib

    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    assert cfg["networkmodel"]["prior_file"] == "priors_lognormal.toml"


def test_lognormal_spec_values():
    pr = _lognormal()
    assert pr.mode == "penalty" and pr.aggregation == "sum" and pr.n_hyper == 0
    rows = {r["parameter"]: r for r in pr.rows}
    for name, r in rows.items():
        if name == "tf_scale":
            assert r["family"] == "flat"
            continue
        k = NAMES.index(name)
        assert r["family"] == "lognormal"
        assert math.isclose(r["width"], (math.log(HI[k]) - math.log(LO[k])) / 4.0, rel_tol=1e-15)
        if not name.startswith("c_k"):
            assert math.isclose(r["center"], math.sqrt(LO[k] * HI[k]), rel_tol=1e-15)


def test_ck_centre_beta_or_design_middle_fallback():
    pr = _lognormal()
    rows = {r["parameter"]: r for r in pr.rows}
    assert rows["c_k[K0]"]["center"] == 0.3 and "KinOpt" in rows["c_k[K0]"]["source"]
    for k in ("c_k[K1]", "c_k[K2]"):
        assert math.isclose(rows[k]["center"], math.sqrt(1e-4 * 11.0), rel_tol=1e-15)
        assert rows[k]["source"].startswith("KinOpt β ≤ 0: not usable as centre")
    assert pr.fallback_entities() == ["c_k[K1]", "c_k[K2]"]


def test_strength_is_one_pseudo_observation_sum():
    """strength = 1 pseudo-observation per parameter: the runner passes kappa_1 (objective weight of one observation);
    the file says strength = "pseudo_observation" with n = 1."""
    from networkmodel.priors import load_spec, resolve

    spec = load_spec(ROOT / "priors_lognormal.toml")
    assert spec["global"]["strength"] == "pseudo_observation" and spec["global"].get("pseudo_observations") == 1.0
    pr = resolve(spec, NAMES, LO, HI, kinopt_beta=BETA, pseudo_observation_weight=5.6e-4)
    assert pr.strength == 5.6e-4
    with pytest.raises(ValueError, match="pseudo_observation"):
        resolve(spec, NAMES, LO, HI, kinopt_beta=BETA)


def test_partial_pooling_adds_mu_tau_hyperparameters_and_term():
    import jax
    import jax.numpy as jnp

    pr = resolve_partial = _lognormal("partial")
    assert pr.n_hyper == 2
    hyp = pr.hyper_rows
    assert [h["parameter"] for h in hyp] == ["c_k_hyper[mu]", "c_k_hyper[tau]"]
    for h in hyp:
        assert h["source"] and h["lower"] > 0 and h["upper"] > h["lower"]
    x = np.array([0.2, 0.05, 1.5, 1.0, 0.05, 0.5, 0.05, 0.1, 1.0, 1.0])
    m, tau = 0.4, 0.8  # physical hyper coordinates: exp(μ), τ
    t = float(resolve_partial.term(jnp.asarray(x), jnp.asarray([m, tau])))
    # manual: independent lognormal residuals for the non-c_k groups + the pooled c_k term (sum, strength s)
    s = pr.strength
    ind = 0.0
    for r, v in zip(pr.rows, x):
        if r["family"] == "lognormal" and r["pooling"] == "none":
            ind += ((math.log(v) - math.log(r["center"])) / r["width"]) ** 2
    mu = math.log(m)
    lc = np.log(x[:3])
    mu0, smu = hyp[0]["center"], hyp[0]["width"]
    stau = hyp[1]["width"]
    pooled = float(np.sum(((lc - mu) / tau) ** 2)) + 2 * 3 * math.log(tau) + ((mu - mu0) / smu) ** 2 + (tau / stau) ** 2
    assert math.isclose(t, s * (ind + pooled), rel_tol=1e-12)
    g = jax.grad(lambda h: resolve_partial.term(jnp.asarray(x), h))(jnp.asarray([m, tau]))
    assert np.all(np.isfinite(np.asarray(g)))
    with pytest.raises(ValueError, match="hyperparameters"):
        resolve_partial.term(jnp.asarray(x))


def test_partial_pooling_round_trip_and_adapters(tmp_path):
    import jax.numpy as jnp

    from networkmodel.priors import Prior

    pr = _lognormal("partial")
    pr.to_csv(tmp_path / "p.csv")
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n_hyper == 2 and back.n == pr.n
    x = jnp.asarray(np.linspace(0.05, 2.0, len(NAMES)))
    h = jnp.asarray([0.4, 0.8])
    assert float(back.term(x, h)) == float(pr.term(x, h))
    meta = pr.metadata("abc")
    assert [h["parameter"] for h in meta["hyperparameters"]] == ["c_k_hyper[mu]", "c_k_hyper[tau]"]
    with pytest.raises(ValueError, match="partial"):
        pr.to_petab()


def test_prior_term_from_theta_splits_the_hyper_tail():
    """backend.prior_term_from_theta: model coordinates via the slices (softplus), hyper tail softplus as well."""
    import jax
    import jax.numpy as jnp

    from networkmodel.backend import prior_term_from_theta

    pr = _lognormal("partial")
    slices = {"c_k": slice(0, 3), "A_i": slice(3, 4), "B_i": slice(4, 5), "C_i": slice(5, 6), "D_i": slice(6, 7),
              "Dp_i": slice(7, 8), "E_i": slice(8, 9), "tf_scale": slice(9, 10)}
    raw = jnp.asarray(np.linspace(-2.0, 1.0, 12))
    sp = jax.nn.softplus(raw)
    order = ["c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"]
    phys = jnp.concatenate([sp[slices[k]] for k in order])
    assert float(prior_term_from_theta(pr, raw, slices)) == float(pr.term(phys, sp[10:]))
    ind = _lognormal()
    assert float(prior_term_from_theta(ind, raw[:10], slices)) == float(ind.term(phys))


def test_pseudo_observation_weight_from_the_file_and_the_run_counts():
    """kappa_1 = mean_m(noise_var_m / N_m): noise_var from the priors file, N_m = the run's observation counts.
    With the B4 counts (28/18/56) it reproduces the session-1 calibration (5.566e-4)."""
    from networkmodel.priors import load_spec, pseudo_observation_weight

    spec = load_spec(ROOT / "priors_lognormal.toml")
    w = pseudo_observation_weight(spec, {"protein": 28, "mrna": 18, "phospho": 56})
    nv = spec["global"]["noise_var"]
    assert math.isclose(w, (nv["protein"] / 28 + nv["mrna"] / 18 + nv["phospho"] / 56) / 3, rel_tol=1e-15)
    assert abs(w - 5.566e-4) < 1e-6
    w2 = pseudo_observation_weight(spec, {"protein": 28, "mrna": 0, "phospho": 56})  # a modality without data
    assert math.isclose(w2, (nv["protein"] / 28 + nv["phospho"] / 56) / 2, rel_tol=1e-15)


def test_positive_beta_outside_the_design_box_falls_back():
    """Review M4: a KinOpt β > 0 outside the c_k design box is not usable as a centre either (no abort)."""
    from networkmodel.priors import load_spec, resolve

    spec = load_spec(ROOT / "priors_lognormal.toml")
    pr = resolve(spec, NAMES, LO, HI, kinopt_beta={"K0": 1e-6, "K1": 20.0, "K2": 0.5}, pseudo_observation_weight=5e-4)
    rows = {r["parameter"]: r for r in pr.rows}
    for k in ("c_k[K0]", "c_k[K1]"):
        assert math.isclose(rows[k]["center"], math.sqrt(1e-4 * 11.0), rel_tol=1e-15)
        assert "outside the design box" in rows[k]["source"]
    assert rows["c_k[K2]"]["center"] == 0.5
    assert pr.fallback_entities() == ["c_k[K0]", "c_k[K1]"]
