"""T1.3 (DECISIONS_M2 item 5; memo .mx/decisions/T1.3.md): analytic observable scaling, an option.

Per series j (protein, mRNA, phosphosite) with unnormalised model observable h and data y:
  analytic_scale:        s = Σ w y h / Σ w h²,               prediction s·h
  analytic_scale_offset: s = cov_w(h, y) / var_w(h), b = ȳ − s h̄,   prediction s·h + b
Default "fold_change" (unchanged): h(t) / h(base)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.dummy_fixtures import networkmodel_dummy_frames

IDS = np.array([0, 0, 0, 0, 1, 1, 1])
W = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 0.5, 1.0])
H = np.array([0.3, 0.5, 0.9, 1.4, 2.0, 2.5, 3.5])
Y = np.array([1.0, 1.4, 3.1, 4.0, 0.9, 1.0, 1.9])


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _lstsq(mode, j):
    k = IDS == j
    A = H[k][:, None] if mode == "analytic_scale" else np.column_stack([H[k], np.ones(k.sum())])
    sw = np.sqrt(W[k])
    return np.linalg.lstsq(A * sw[:, None], Y[k] * sw, rcond=None)[0]


@pytest.mark.parametrize("mode", ["analytic_scale", "analytic_scale_offset"])
def test_closed_form_is_the_weighted_least_squares_solution(mode):
    from networkmodel.observable_scaling import series_scales

    s, b = series_scales(H, Y, W, IDS, 2, mode, xp=np)
    for j in range(2):
        ref = _lstsq(mode, j)
        assert s[j] == pytest.approx(ref[0], rel=1e-12)
        assert b[j] == pytest.approx(0.0 if mode == "analytic_scale" else ref[1], rel=1e-10, abs=1e-12)


def test_degenerate_series_get_the_smallest_scale_and_finite_gradients():
    import jax
    import jax.numpy as jnp

    from networkmodel.observable_scaling import S_MIN, series_scales

    h = np.array([0.0, 0.0, 2.0, 2.0])
    y = np.array([1.0, 2.0, 1.0, 3.0])
    ids = np.array([0, 0, 1, 1])
    s, b = series_scales(h, y, np.ones(4), ids, 2, "analytic_scale", xp=np)
    assert s[0] == S_MIN and s[1] == pytest.approx(1.0)  # h = 0: the prediction is 0 whatever s is
    s, b = series_scales(h, y, np.ones(4), ids, 2, "analytic_scale_offset", xp=np)  # constant h: offset only
    assert s[1] == S_MIN and s[1] * 2.0 + b[1] == pytest.approx(2.0)  # the prediction is ȳ
    for mode in ("analytic_scale", "analytic_scale_offset"):
        def f(x, mode=mode):
            s, b = series_scales(x, jnp.asarray(y), jnp.ones(4), ids, 2, mode, xp=jnp)
            return jnp.sum((s[ids] * x + b[ids] - y) ** 2)

        assert np.all(np.isfinite(np.asarray(jax.grad(f)(jnp.asarray(h)))))


@pytest.mark.parametrize("mode", ["analytic_scale", "analytic_scale_offset"])
def test_scales_are_bounded_above_zero_and_offsets_stay_signed(mode):
    """DECISIONS_S6 3a: s >= S_MIN > 0; the offset is the exact minimiser at that s (a projected inner solution)."""
    from networkmodel.observable_scaling import S_MIN, series_scales

    h = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0])
    y = np.array([4.0, 3.0, 2.0, 1.0, -3.0, -2.0, -1.0])  # series 0 falls while h rises; series 1 rises, below 0
    ids = np.array([0, 0, 0, 0, 1, 1, 1])
    s, b = series_scales(h, y, np.ones(7), ids, 2, mode, xp=np)
    assert np.all(s >= S_MIN)
    for j in range(2):
        k = ids == j
        grid = np.concatenate([[S_MIN], np.linspace(S_MIN, 5.0, 20001)])

        def best_b(sj):
            return np.mean(y[k] - sj * h[k]) if mode == "analytic_scale_offset" else 0.0

        sse = [np.sum((y[k] - g * h[k] - best_b(g)) ** 2) for g in grid]
        got = np.sum((y[k] - s[j] * h[k] - b[j]) ** 2)
        assert got <= min(sse) + 1e-9
        assert b[j] == pytest.approx(best_b(s[j]), abs=1e-12)
    if mode == "analytic_scale_offset":
        assert s[0] == S_MIN and b[0] < 4.0 and s[1] == pytest.approx(1.0) and b[1] == pytest.approx(-4.0)


def _loss_setup(scaling):
    from networkmodel.backend import detect_data_mode
    from networkmodel.cache import prepare_fast_loss_data

    idx, prot, rna, pho, times = networkmodel_dummy_frames()
    data = prepare_fast_loss_data(idx, prot, rna, pho, times)
    if scaling is not None:
        data["observable_scaling"] = scaling
    return idx, data, detect_data_mode(loss_data=data), times


def _trajectory(seed=0):
    return np.random.default_rng(seed).uniform(0.2, 3.0, size=(3, 6))


def _loss(data, mode, Yt):
    from networkmodel.backend import multimodal_loss_from_trajectory

    total, parts = multimodal_loss_from_trajectory(Yt, data, mode, networkmodel_layout=True)
    return float(total), {k: float(v) for k, v in parts.items()}


def test_loss_uses_the_optimal_scales_and_default_is_unchanged():
    import jax.numpy as jnp

    _, plain, mode, _ = _loss_setup(None)
    _, explicit, _, _ = _loss_setup("fold_change")
    _, scaled, _, _ = _loss_setup("analytic_scale")
    for seed in range(5):
        Yt = jnp.asarray(_trajectory(seed))
        assert _loss(plain, mode, Yt) == _loss(explicit, mode, Yt)
    # protein: two series of two rows; each exactly fitted by s h only if y is proportional to h
    Yt = _trajectory(1)
    _, parts = _loss(scaled, mode, jnp.asarray(Yt))
    expected = 0.0
    for p in (0, 1):
        k = np.asarray(scaled["p_prot"]) == p
        t = np.asarray(scaled["t_prot"])[k]
        y = np.asarray(scaled["obs_prot"])[k]
        h = Yt[t, 3 * p + 1] + Yt[t, 3 * p + 2]  # total protein
        s = np.dot(y, h) / np.dot(h, h)
        expected += np.sum((s * h - y) ** 2)
    assert parts["protein"] == pytest.approx(expected / len(scaled["p_prot"]), rel=1e-12)
    assert parts["mrna"] == pytest.approx(0.0, abs=1e-24)  # one row per series: fitted exactly


def test_gradient_through_the_closed_form_matches_finite_differences():
    import jax
    import jax.numpy as jnp

    from networkmodel.backend import multimodal_loss_from_trajectory

    for scaling in ("analytic_scale", "analytic_scale_offset"):
        _, data, mode, _ = _loss_setup(scaling)
        f = lambda Yt: multimodal_loss_from_trajectory(Yt, data, mode, networkmodel_layout=True)[0]  # noqa: E731
        Y0 = _trajectory(2)
        assert float(f(jnp.asarray(Y0))) != _loss(_loss_setup(None)[1], mode, jnp.asarray(Y0))[0]  # scaling is applied
        g = np.asarray(jax.grad(f)(jnp.asarray(Y0)))
        h = 1e-6
        fd = np.zeros_like(Y0)
        for i in np.ndindex(Y0.shape):
            e = np.zeros_like(Y0)
            e[i] = h
            fd[i] = (float(f(jnp.asarray(Y0 + e))) - float(f(jnp.asarray(Y0 - e)))) / (2 * h)
        np.testing.assert_allclose(g, fd, atol=1e-7)


def test_exported_predictions_reproduce_the_loss_residuals():
    import jax.numpy as jnp

    from networkmodel.observable_scaling import scales_from_trajectory
    from networkmodel.simulate import measure_trajectory

    idx, data, mode, times = _loss_setup("analytic_scale_offset")
    idx = SimpleNamespace(N=2, proteins=["P1", "P2"], sites=[["S1"], ["S1"]], n_sites=np.array([1, 1]),
                          offset_y=np.array([0, 3]), n_states=np.array([2, 2]), p2i=idx.p2i)
    Yt = _trajectory(3)
    scales = scales_from_trajectory(Yt, data, idx)
    assert ("protein", "P1") in scales and ("phospho", "P2", "S1") in scales and ("rna", "P1") in scales
    dfp, dfr, dfph = measure_trajectory(Yt, idx, times, times, times, times, scales=scales)
    _, parts = _loss(data, mode, jnp.asarray(Yt))
    _, prot, _, _, _ = networkmodel_dummy_frames()
    m = prot.merge(dfp, on=["protein", "time"])
    assert np.mean((m["pred_fc"] - m["fc"]) ** 2) == pytest.approx(parts["protein"], rel=1e-10, abs=1e-20)
    plain = measure_trajectory(Yt, idx, times, times, times, times)[0]
    assert plain["pred_fc"].iloc[0] == 1.0  # without scales: fold change, 1 at the baseline


def test_config_key():
    from config_loader import load_config_toml

    import networkmodel.config as nm_config

    assert load_config_toml("config.toml").observable_scaling == "fold_change"
    assert nm_config.OBSERVABLE_SCALING == "fold_change"
