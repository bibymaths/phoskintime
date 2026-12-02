"""LK-1 (final phase): the observation model seam, the log fold-change Gaussian likelihood, exact χ² profile
thresholds, n_eff from residual autocorrelation (N36), the control reference, signed smoothing and fitted λ."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402


def _loss_data():
    from networkmodel.backend import detect_data_mode
    from networkmodel.cache import prepare_fast_loss_data
    from tests.dummy_fixtures import networkmodel_dummy_frames

    idx, prot, rna, pho, times = networkmodel_dummy_frames()
    ld = prepare_fast_loss_data(idx, prot, rna, pho, times)
    ld["prot_base_idx"] = 0
    ld["rna_base_idx"] = 0
    ld["pho_base_idx"] = 0
    return ld, detect_data_mode(loss_data=ld), np.asarray(times, float)


def _legacy_loss(Y, ld, mode, weights):
    """The data term as written before the predict_observables seam (non-network layout), for the identity check."""
    from networkmodel.backend import _extract_offsets

    offsets, _ = _extract_offsets(jnp.asarray(ld["prot_map"], dtype=jnp.int32))
    total, out = 0.0, {}
    for m, key, lam, idx in (("protein", "prot", "protein", 1), ("mrna", "rna", "rna", 0)):
        if getattr(mode, f"fit_{m}"):
            p, t = jnp.asarray(ld[f"p_{key}"]), jnp.asarray(ld[f"t_{key}"])
            obs, w = jnp.asarray(ld[f"obs_{key}"]), jnp.asarray(ld[f"w_{key}"])
            pred = Y[t, offsets[p] + idx]
            loss = jnp.sum(w * (pred - obs) ** 2) / jnp.maximum(jnp.sum(w), 1.0)
            total, out[m] = total + float(weights.get(lam, 1.0)) * loss, loss
    if mode.fit_phospho:
        p, s, t = (jnp.asarray(ld[k]) for k in ("p_pho", "s_pho", "t_pho"))
        obs, w = jnp.asarray(ld["obs_pho"]), jnp.asarray(ld["w_pho"])
        pred = Y[t, offsets[p] + 2 + s]
        loss = jnp.sum(w * (pred - obs) ** 2) / jnp.maximum(jnp.sum(w), 1.0)
        total, out["phospho"] = total + float(weights.get("phospho", 1.0)) * loss, loss
    return total, out


def test_seam_keeps_the_linear_loss_bit_identical():
    from networkmodel.backend import multimodal_loss_from_trajectory

    ld, mode, times = _loss_data()
    rng = np.random.default_rng(3)
    width = int(np.max(np.asarray(ld["prot_map"])[:, 0] + 2 + np.asarray(ld["prot_map"])[:, 1]))
    Y = jnp.asarray(rng.uniform(0.5, 2.0, size=(times.size, width)))
    weights = {"protein": 0.7, "rna": 1.3, "phospho": 0.4}
    new_total, new = multimodal_loss_from_trajectory(Y, ld, mode, weights=weights)
    old_total, old = _legacy_loss(Y, ld, mode, weights)
    assert float(new_total) == float(old_total)
    assert {k: float(v) for k, v in new.items()} == {k: float(v) for k, v in old.items()}


def test_likelihood_rows_exclude_baseline_ones_and_reject_nonpositive():
    from networkmodel.backend import likelihood_rows

    ld, mode, _ = _loss_data()
    rows = likelihood_rows(ld, mode)
    obs, t = np.asarray(ld["obs_prot"]), np.asarray(ld["t_prot"])
    assert rows["protein"]["n"] == int(np.sum(~((t == 0) & (obs == 1.0))))
    np.testing.assert_allclose(rows["protein"]["z"], np.log(obs[rows["protein"]["index"]]))
    assert "mrna" not in likelihood_rows(ld, mode, {"rna": 0.0})  # λ_m = 0: not in the likelihood
    bad = dict(ld, obs_rna=np.asarray(ld["obs_rna"]) * -1.0)
    with pytest.raises(ValueError, match="positive"):
        likelihood_rows(bad, mode)


def test_profiled_sigma_is_the_minimum_over_fixed_sigma():
    from networkmodel.backend import log_fc_gaussian_nll, profiled_log_fc_gaussian_nll

    rng = np.random.default_rng(0)
    z = rng.normal(size=12)
    rows = {"protein": {"index": np.arange(12), "z": z, "w": np.ones(12), "n": 12, "sum_log_w": 0.0}}
    pred = jnp.exp(jnp.asarray(z + rng.normal(scale=0.2, size=12)))
    preds = {"protein": (pred, None, None)}
    prof, br = profiled_log_fc_gaussian_nll(preds, rows)
    with pytest.raises(ValueError, match="estimated"):
        log_fc_gaussian_nll(preds, rows, noise_sigma="profiled")  # no longer a noise treatment of the problem
    sig = float(br["sigma_protein"])
    assert sig == pytest.approx(np.sqrt(float(br["rss_protein"]) / 12))
    grid = sig * np.exp(np.linspace(-1, 1, 41))
    fixed = [float(log_fc_gaussian_nll(preds, rows, noise_sigma="fixed", noise_delta={"protein": g})[0]) for g in grid]
    assert float(prof) == pytest.approx(min(fixed), rel=1e-4)
    assert float(prof) <= min(fixed) + 1e-12
    # fixed formula, by hand
    rss = float(br["rss_protein"])
    by_hand = 12 * np.log(0.3) + rss / (2 * 0.09) + 6 * np.log(2 * np.pi)
    assert float(log_fc_gaussian_nll(preds, rows, noise_sigma="fixed", noise_delta={"protein": 0.3})[0]) == \
        pytest.approx(by_hand)


def test_log_model_refuses_a_penalty_prior_and_evaluates():
    from networkmodel.backend import make_simple_objective
    from networkmodel.priors import Prior

    ld, mode, times = _loss_data()
    sys = SimpleNamespace(observation_model="log_fc_gaussian", noise_sigma="fixed",
                          noise_delta={"protein": 0.1, "mrna": 0.1, "phospho": 0.1})
    width = int(np.max(np.asarray(ld["prot_map"])[:, 0] + 2 + np.asarray(ld["prot_map"])[:, 1]))
    penalty = Prior(rows=[{"parameter": "x", "group": "A_i", "entity": "", "family": "normal", "center": 1.0,
                           "width": 1.0, "scale": "linear", "pooling": "none"}], mode="penalty", strength=1.0,
                    aggregation="sum", source="t", initialization={})
    with pytest.raises(ValueError, match="penalty"):
        make_simple_objective(ld, mode, times, sys=sys, prior=penalty, networkmodel_layout=False,
                              y0=np.ones(width))
    f = make_simple_objective(ld, mode, times, sys=sys, networkmodel_layout=False, y0=np.ones(width),
                              return_breakdown=True)
    total, br = f(jnp.zeros(width))
    assert np.isfinite(float(total)) and "sigma_protein" in br and "mse_protein" in br


def test_linear_model_refuses_a_likelihood_prior():
    """V13: a likelihood-mode prior (nats) added to the linear MSE data term (objective units) is an error, not a warning;
    the linear model still takes a penalty-mode prior and no prior."""
    from networkmodel.backend import make_simple_objective
    from networkmodel.priors import Prior

    ld, mode, times = _loss_data()
    sys = SimpleNamespace(observation_model="linear_fc_mse")
    width = int(np.max(np.asarray(ld["prot_map"])[:, 0] + 2 + np.asarray(ld["prot_map"])[:, 1]))

    def prior(mode_):
        return Prior(rows=[{"parameter": "x", "group": "A_i", "entity": "", "family": "normal", "center": 1.0,
                            "width": 1.0, "scale": "linear", "pooling": "none"}], mode=mode_, strength=1.0,
                     aggregation="sum", source="t", initialization={})

    with pytest.raises(ValueError, match="likelihood.*linear_fc_mse|linear_fc_mse.*likelihood"):
        make_simple_objective(ld, mode, times, sys=sys, prior=prior("likelihood"), networkmodel_layout=False,
                              y0=np.ones(width))
    for ok in (prior("penalty"), None):
        make_simple_objective(ld, mode, times, sys=sys, prior=ok, networkmodel_layout=False, y0=np.ones(width))


def test_profile_thresholds():
    from networkmodel.utils import PROFILE_CHI2_95, profile_threshold

    assert profile_threshold(0.04, 100) == PROFILE_CHI2_95 * 0.04 / 100  # legacy rule unchanged
    assert profile_threshold(123.0, 100, observation_model="log_fc_gaussian") == pytest.approx(1.9207294103470621)
    assert profile_threshold(1.0, 100, observation_model="log_fc_gaussian", inflation=2.5) == \
        pytest.approx(2.5 * PROFILE_CHI2_95 / 2)
    assert np.isnan(profile_threshold(float("nan"), 10, observation_model="log_fc_gaussian"))


def test_n_eff_from_autocorrelation():
    from networkmodel.utils import lag1_autocorrelation, n_eff_autocorrelation

    rng = np.random.default_rng(1)
    rho = 0.6
    series = []
    for _ in range(200):
        e = np.zeros(30)
        e[0] = rng.normal()
        for t in range(1, 30):
            e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
        series.append(e)
    assert lag1_autocorrelation(series) == pytest.approx(rho, abs=0.03)
    out = n_eff_autocorrelation({"protein": series, "mrna": [rng.normal(size=9) for _ in range(50)]})
    assert out["protein"]["n_eff"] == pytest.approx(6000 * (1 - rho) / (1 + rho), rel=0.1)
    assert out["mrna"]["n_eff"] <= out["mrna"]["n"]
    alt = n_eff_autocorrelation({"protein": [np.array([1.0, -1.0, 1.0, -1.0])]})  # ρ < 0: no gain
    assert alt["protein"]["n_eff"] == 4 and alt["total"]["inflation"] == 1.0


def test_baseline_times_for_reference():
    from networkmodel.baselines import baseline_times_for

    tp = {"protein": [0.0, 1.0], "phospho": [0.0, 1.0], "rna": [4.0, 8.0]}
    assert baseline_times_for("baseline_time", tp) == {"protein": 0.0, "phospho": 0.0, "rna": 4.0}
    assert baseline_times_for("control", tp) == {"protein": 0.0, "phospho": 0.0, "rna": 0.0}
    assert baseline_times_for("control", tp, {"protein": 0.0, "phospho": 0.0, "rna": 4.0})["rna"] == 4.0  # recorded


def test_control_reference_requires_pre_equilibration_and_unscaled_data():
    from networkmodel.options import OptionError, check_combinations

    with pytest.raises(OptionError, match="steady_state_all"):
        check_combinations({"observable_reference": "control"}, initial_condition_policy="data")
    with pytest.raises(OptionError, match="scaling_method"):
        check_combinations({"observable_reference": "control"}, scaling_method="fc_start",
                           initial_condition_policy="steady_state_all")
    check_combinations({"observable_reference": "control"}, scaling_method="none",
                       initial_condition_policy="steady_state_all")


def test_signed_smoothing_targets():
    from networkmodel.tf_orphans import row_targets, smooth_rows

    w = np.array([0.6, -0.2, 0.0, 0.5, 0.5, 0.0, 0.0])
    rows = np.array(["a", "a", "a", "b", "b", "c", "c"])
    u, cls = row_targets(w, rows, signed="magnitude", edge_signs=[1, 1, -1, 1, 1, 1, 1])
    assert cls == {"a": "negative_signed", "b": "regular", "c": "all_zero"}
    np.testing.assert_allclose(u[:3], [0.8 / 3, -0.8 / 3, -0.8 / 3])  # zero edge takes its network sign (−)
    np.testing.assert_allclose(u[3:], [0.5, 0.5, 0.5, 0.5])
    sm, st = smooth_rows(w, rows, 0.5, zero_rows="uniform", what="t", signed="magnitude",
                         edge_signs=[1, 1, -1, 1, 1, 1, 1])
    assert st["rows_negative_smoothed"] == 1
    legacy, _ = smooth_rows(w, rows, 0.5, zero_rows="uniform", what="t")
    np.testing.assert_array_equal(legacy[:3], w[:3])  # exclude (legacy): the negative row is left unchanged


def test_fitted_lambda_groups_and_network_update():
    from scipy import sparse

    from networkmodel.network import System
    from networkmodel.params import init_raw_params, unpack_params

    defaults = {"A_i": [1.0], "B_i": [0.05], "C_i": [0.5], "D_i": [0.05], "E_i": [1.0], "c_k": [1.0],
                "tf_scale": 1.0, "Dp_i": [0.1], "lambda_kin": 0.3, "lambda_tf": 1e-3}
    bounds = {k: (1e-3, 10.0) for k in ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")}
    theta0, slices, xl, xu = init_raw_params(defaults, custom_bounds=bounds)
    assert list(slices)[-2:] == ["lambda_kin", "lambda_tf"]
    p = unpack_params(theta0, slices)
    assert p["lambda_kin"] == pytest.approx(0.3)
    assert np.ndim(p["lambda_tf"]) == 0
    sys_ = System.__new__(System)
    for k in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i"):
        setattr(sys_, k, np.zeros(1))
    W0, W1 = sparse.csr_matrix(np.array([[1.0, 0.0]])), sparse.csr_matrix(np.array([[0.5, 0.5]]))
    T0, T1 = sparse.csr_matrix(np.array([[0.0, 2.0], [0.0, 0.0]])), sparse.csr_matrix(np.array([[1.0, 1.0], [0, 0]]))
    sys_.smoothing_targets = {"W0": W0, "W1": W1, "TF0": T0, "TF1": T1}
    sys_.update(**{k: p[k] for k in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale")},
                lambda_kin=0.5, lambda_tf=0.25)
    np.testing.assert_allclose(sys_.W_global.toarray(), [[0.75, 0.25]])
    np.testing.assert_allclose(sys_.tf_mat.toarray(), [[0.25, 1.75], [0, 0]])
    np.testing.assert_allclose(sys_.tf_deg, [2.0, 1.0])


def test_likelihood_priors_file_resolves():
    from pathlib import Path

    from networkmodel.priors import load_spec, resolve

    spec = load_spec(Path(__file__).resolve().parents[1] / "priors_likelihood.toml")
    names = ["A_i[X]", "B_i[X]", "C_i[X]", "D_i[X]", "E_i[X]", "c_k[K]", "tf_scale", "Dp_i[X_S_1]", "lambda_kin"]
    lo = np.full(len(names), 1e-3)
    hi = np.full(len(names), 10.0)
    hi[-1] = 1.0
    prior = resolve(spec, names, lo, hi, kinopt_beta={"K": 0.5})
    assert prior.mode == "likelihood" and prior.rows[-1]["family"] == "flat"
    assert np.isfinite(float(prior.term(np.full(len(names), 0.5))))


def test_ck_prior_centre_design_rewrites_kinopt_beta():
    from networkmodel.priors import with_ck_centre

    spec = {"group": {"c_k": {"center": "kinopt_beta", "center_fallback": "design_geomean", "source": "s"}},
            "entity": {"c_k:ABL2": {"center": "kinopt_beta", "source": "e"}, "A_i:X": {"center": 1.0}}}
    out = with_ck_centre(spec, "design")
    assert out["group"]["c_k"]["center"] == "design_geomean" and "center_fallback" not in out["group"]["c_k"]
    assert out["entity"]["c_k:ABL2"]["center"] == "design_geomean" and out["entity"]["A_i:X"]["center"] == 1.0
    assert with_ck_centre(spec, "kinopt_beta") is spec
