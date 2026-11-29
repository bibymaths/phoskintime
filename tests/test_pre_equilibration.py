"""T1.2 (DECISIONS_M2 item 4; memo .mx/decisions/T1.2.md): pre-equilibration — all states at the steady state under
the pre-stimulus drive (held at its first knot) before t = 0, with implicit gradients. Option
[networkmodel] initial_condition_policy = "steady_state_all"; default "data" (unchanged)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_rhs_parity import _make_sys, _random_params

todo = pytest.mark.xfail(strict=True, reason="T1.2: not implemented yet")


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _toy(y, p):
    """Nonlinear two-state system: R' = a/(1+P) - b R; P' = c R - d P (stable, one positive steady state)."""
    import jax.numpy as jnp

    a, b, c, d = p
    return jnp.stack([a / (1.0 + y[1]) - b * y[0], c * y[0] - d * y[1]])


P = np.array([2.0, 0.5, 1.5, 0.3])


@todo
def test_residual_and_gradient_of_the_steady_state():
    import jax
    import jax.numpy as jnp

    from common.initial_conditions import nonlinear_steady_state

    solve = lambda p: nonlinear_steady_state(_toy, jnp.ones(2), p)  # noqa: E731
    y = solve(jnp.asarray(P))
    assert float(np.max(np.abs(_toy(y, jnp.asarray(P))))) <= 1e-8 and np.all(np.asarray(y) > 0)
    h = 1e-6
    fd = np.stack([(np.asarray(solve(jnp.asarray(P + h * e))) - np.asarray(solve(jnp.asarray(P - h * e)))) / (2 * h)
                   for e in np.eye(4)], axis=1)
    np.testing.assert_allclose(np.asarray(jax.jacrev(solve)(jnp.asarray(P))), fd, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(solve)(jnp.asarray(P))), fd, rtol=1e-6)  # EB Hessian path
    H = np.asarray(jax.jacfwd(jax.jacfwd(lambda p: jnp.sum(solve(p))))(jnp.asarray(P)))
    assert np.all(np.isfinite(H))


@todo
def test_unstable_negative_or_unsolved_states_are_not_accepted():
    import jax.numpy as jnp

    from common.initial_conditions import nonlinear_steady_state, steady_state_report

    unstable = lambda y, p: p * (y - 1.0)  # noqa: E731  root y = 1 is unstable for p > 0
    assert np.all(np.isnan(nonlinear_steady_state(unstable, jnp.full(2, 1.1), jnp.asarray(1.0))))
    negative = lambda y, p: -(y + p)  # noqa: E731
    assert np.all(np.isnan(nonlinear_steady_state(negative, jnp.zeros(2), jnp.asarray(1.0))))
    no_root = lambda y, p: jnp.exp(-y) + p  # noqa: E731
    assert np.all(np.isnan(nonlinear_steady_state(no_root, jnp.zeros(2), jnp.asarray(1.0))))
    zero = lambda y, p: -p * y  # noqa: E731  a state without inflow rests at exactly 0: accepted
    np.testing.assert_allclose(nonlinear_steady_state(zero, jnp.ones(2), jnp.asarray(0.5)), 0.0, atol=1e-12)
    rep = steady_state_report(unstable, np.ones(2), 1.0)
    assert rep["max_abs_rate"] == 0.0 and rep["max_real_eigenvalue"] == pytest.approx(1.0) and rep["min_state"] == 1.0


@todo
@pytest.mark.parametrize("model_id", [0, 1, 2, 4], ids=["distributive", "sequential", "combinatorial", "saturation"])
def test_network_steady_state_is_a_rest_point_of_the_fit_rhs(model_id, monkeypatch):
    import jax.numpy as jnp

    import networkmodel.config as nm_config
    from networkmodel.backend import make_networkmodel_rhs, network_steady_state

    monkeypatch.setattr(nm_config, "MODEL", model_id)
    rng = np.random.default_rng(7 + model_id)
    sys = _make_sys(2 if model_id == 2 else 0, rng)
    par = {k: jnp.asarray(v) for k, v in _random_params(sys, rng).items()}
    par["tf_scale"] = jnp.asarray(0.8)
    rhs = make_networkmodel_rhs(sys)
    y = network_steady_state(rhs, par, jnp.ones(sys.idx.state_dim), t0=0.0)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(rhs(jnp.float64(0.0), y, par)))) <= 1e-8
    assert float(np.min(y)) >= -1e-8


@todo
def test_config_key_and_default():
    from config_loader import load_config_toml
    import networkmodel.config as nm_config

    cfg = load_config_toml("config.toml")
    assert cfg.initial_condition_policy == "data" and cfg.steady_state_tol == 1e-8
    assert nm_config.INITIAL_CONDITION_POLICY == "data"


@todo
def test_config_rejects_an_unknown_policy(tmp_path):
    from pathlib import Path

    from config_loader import load_config_toml

    text = Path("config.toml").read_text()
    bad = text.replace("[networkmodel]\n", '[networkmodel]\ninitial_condition_policy = "pre"\n', 1)
    (tmp_path / "c.toml").write_text(bad)
    with pytest.raises(ValueError, match="initial_condition_policy"):
        load_config_toml(tmp_path / "c.toml")


@todo
def test_system_y0_follows_the_policy():
    from networkmodel.network import System

    class Stub:
        idx = None
        ic_policy = "data"
        custom_y0 = np.array([1.0, 2.0])

    np.testing.assert_array_equal(System.y0(Stub()), [1.0, 2.0])
    called = {}
    stub = Stub()
    stub.ic_policy = "steady_state_all"
    stub.data_y0 = lambda: np.array([1.0, 2.0])
    stub.steady_state_y0 = lambda: called.setdefault("y", np.array([3.0, 4.0]))
    np.testing.assert_array_equal(System.y0(stub), [3.0, 4.0])
