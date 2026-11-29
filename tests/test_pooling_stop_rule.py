"""DECISIONS_S5 item 2: stop rule on the hyperparameters (two consecutive iterations, 50 at most), objective change as a
diagnostic only, non-convergence flagged, and an indefinite Hessian direction leaves its members out of the update
instead of aborting."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.test_pooling_general import KAPPA, _c_k_prior, _draw, _run, _small

todo = pytest.mark.xfail(strict=True, reason="DECISIONS_S5 2: not implemented yet")


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _scripted(taus_m, objective=None):
    """Inner step whose M-step is driven by the member values given per iteration."""
    calls = []

    def inner(values, theta):
        i = len(calls)
        calls.append(values)
        m = np.asarray(taus_m[min(i, len(taus_m) - 1)], float)
        return {"theta": theta, "objective": objective(i) if objective else 1.0, "ln_members": {"g": m},
                "V": {"g": np.full(m.size, 0.25)}}

    return inner, calls


def _fixed_point(m):
    """(mu, tau) the update returns for these members, whatever went in."""
    from networkmodel.empirical_bayes import pool_update

    mu, tau, _ = pool_update(m, np.full(len(m), 0.25))
    return mu, tau


@todo
def test_converged_needs_two_consecutive_small_changes_and_ignores_the_objective():
    from networkmodel.empirical_bayes import MAX_ITER, run_empirical_bayes

    assert MAX_ITER == 50
    m = [-3.0, -1.0]
    start = _fixed_point(m)
    inner, calls = _scripted([m], objective=lambda i: float(10 ** i))  # objective keeps changing
    out = run_empirical_bayes({"g": start}, inner, theta0=np.zeros(1))
    assert out["status"] == "converged" and out["iterations"] == 2  # one small change is not enough
    assert out["history"][1]["objective_rel_change"] == pytest.approx(9.0)
    assert out["history"][0]["objective_rel_change"] is None


@todo
def test_a_single_small_change_followed_by_a_large_one_does_not_stop():
    from networkmodel.empirical_bayes import run_empirical_bayes

    a, b = [-3.0, -1.0], [-4.0, 1.0]
    inner, _ = _scripted([a, b, b, b])
    out = run_empirical_bayes({"g": _fixed_point(a)}, inner, theta0=np.zeros(1))
    assert out["status"] == "converged" and out["iterations"] == 4


@todo
def test_changes_are_relative():
    """mu = -6 moving by 3e-3 per iteration is a relative change of 5e-4: settled."""
    from networkmodel.empirical_bayes import hyper_change

    assert hyper_change((-6.0, 2.0), (-6.003, 2.001)) == pytest.approx(max(0.003 / 6.0, 0.001 / 2.0))
    assert hyper_change((0.0, 1.0), (0.002, 1.0)) == pytest.approx(0.002)  # |mu| < 1: absolute


@todo
def test_synthetic_tests_now_converge_within_50_iterations():
    for K, seed in ((60, 5), (10, 11), (200, 11)):
        d, informed = _draw(K, seed)
        _, out = _run(d, 0.1, informed)
        assert out["status"] == "converged" and out["iterations"] <= 50


@todo
def test_indefinite_direction_excludes_only_the_members_in_it():
    from networkmodel.empirical_bayes import ln_variances

    f = lambda z: z[0] ** 2 - z[1] ** 2 + 2.0 * z[2] ** 2  # noqa: E731  member 1 is on the negative direction
    for method in ("hessian", "cg"):
        info = {}
        V = ln_variances(f, np.zeros(3), ln_theta=lambda z: z, members=np.arange(3), free=np.ones(3, bool), kappa=0.5,
                         method=method, info=info)
        np.testing.assert_allclose(V[[0, 2]], [0.5, 0.25], rtol=1e-10)
        assert np.isnan(V[1]) and info["indefinite"] == [1]


@todo
def test_a_pool_without_any_variance_keeps_tau_and_is_not_converged():
    from networkmodel.empirical_bayes import run_empirical_bayes

    def inner(values, theta):
        return {"theta": theta, "objective": 1.0, "ln_members": {"g": np.array([-2.0, -2.0])},
                "V": {"g": np.full(2, np.nan)}}

    out = run_empirical_bayes({"g": (-2.0, 0.7)}, inner, theta0=np.zeros(1), max_iter=4)
    assert out["status"] == "empirical_bayes_not_converged" and out["values"]["g"] == (-2.0, 0.7)
    assert out["history"][0]["V"]["g"]["n_used"] == 0


@todo
def test_fit_pools_flags_indefinite_members_and_non_convergence_in_record_and_priors_file(tmp_path):
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import fit_pools

    prior = _c_k_prior(3)
    seen = []

    class Problem:
        def __init__(self, pr):
            pass

        def objective(self, z):
            return KAPPA * (jnp.sum(z[:2] ** 2) - z[2] ** 2)

    out = fit_pools(prior, Problem, lambda p, th, label: (np.array([-1.0, 1.0, 0.0]), 1.0), theta0=np.zeros(3),
                    lower=np.full(3, -9.0), upper=np.full(3, 9.0), fixed=None, kappa=prior.strength,
                    ln_theta=lambda z: z, max_iter=1, on_iteration=lambda rec: seen.append(dict(rec)))
    rec = out["record"]
    assert rec["status"] == "empirical_bayes_not_converged" and rec["converged"] is False
    assert rec["history"][0]["members_indefinite"] == ["c_k[K2]"]
    assert any("NOT CONVERGED" in f for f in rec["flags"]) and any("c_k[K2]" in f for f in rec["flags"])
    assert seen and seen[-1]["status"] == "running" and len(seen[-1]["history"]) == 1
    out["prior"].to_csv(tmp_path / "p.csv")
    text = (tmp_path / "p.csv").read_text()
    assert "NOT CONVERGED" in text and "indefinite" in text
