"""POOLING_GENERAL (owner pooling decisions; design .mx/decisions/POOLING_GENERAL_design.md): pooling of any prior
group, pooling = "empirical_bayes", group_by. Tests a-e use a quadratic data term on ln θ (known posterior), no ODE.

Objective units: f = 2·κ1·(−log posterior), so data = κ1 Σ ((ln θ − d)/σ)² and Cov(ln θ) = 2·κ1·H_f⁻¹."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
KAPPA = 3e-4
SIGMA = 0.1
LO, HI = 1e-6, 50.0
NAMES = ["c_k[K0]", "c_k[K1]", "c_k[K2]", "D_i[P0]", "D_i[P1]", "D_i[P2]", "tf_scale"]


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _spec(groups):
    from networkmodel.priors import load_spec

    spec = load_spec(ROOT / "priors_lognormal.toml")
    for g, keys in groups.items():
        spec["group"][g].update(keys)
    return spec


def _small(groups, spec_path=None, fixed=None):
    from networkmodel.priors import resolve

    return resolve(_spec(groups), NAMES, np.full(7, 1e-4), np.full(7, 10.0), fixed=fixed, kinopt_beta={},
                   pseudo_observation_weight=KAPPA, spec_path=spec_path)


def _c_k_prior(K, pooling="empirical_bayes"):
    from networkmodel.priors import resolve

    spec = _spec({"c_k": {"pooling": pooling, "center": "design_geomean"}})
    spec["group"] = {"c_k": spec["group"]["c_k"]}
    return resolve(spec, [f"c_k[K{k}]" for k in range(K)], np.full(K, LO), np.full(K, HI),
                   pseudo_observation_weight=KAPPA)


def _problem(d, sigma, informed):
    """(inner solver, objective builder) for run_empirical_bayes on the quadratic data term."""
    import jax
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import ln_variances

    K = len(d)
    prior = _c_k_prior(K)
    d, sigma = np.asarray(d, float), np.broadcast_to(np.asarray(sigma, float), (K,))

    def objective(values):
        pr = prior.with_pool_values(values)

        def f(z):
            data = jnp.sum(jnp.where(informed, ((z - d) / sigma) ** 2, 0.0))
            return KAPPA * data + pr.term(jnp.exp(z))

        return f

    def inner(values, z0, *, method="auto"):
        f = objective(values)
        vg = jax.jit(jax.value_and_grad(f))
        res = minimize(lambda z: [np.asarray(v, float) for v in vg(jnp.asarray(z))], z0, jac=True,
                       method="L-BFGS-B", bounds=[(math.log(LO), math.log(HI))] * K,
                       options={"gtol": 1e-14, "ftol": 1e-17, "maxiter": 20000, "maxcor": 100})
        V = ln_variances(f, res.x, ln_theta=lambda z: z, members=np.arange(K), free=np.ones(K, bool), kappa=KAPPA,
                         method=method)
        return {"theta": res.x, "objective": float(res.fun), "ln_members": {"c_k": res.x.copy()}, "V": {"c_k": V}}

    return prior, objective, inner


def _run(d, sigma, informed, **kw):
    from networkmodel.empirical_bayes import run_empirical_bayes

    prior, _, inner = _problem(d, sigma, informed)
    out = run_empirical_bayes(prior.initial_pool_values(), inner, theta0=np.zeros(len(d)), **kw)
    return prior, out


def _settled(out, pool="c_k", tol=1e-3):
    """The parameter part of the stop rule on the last iteration (the objective part needs more than 20 iterations of
    plain EM from a distant start: linear rate about 0.5)."""
    h = out["history"][-1]
    return (abs(h["mu"][pool] - h["mu_fit"][pool]) < tol
            and abs(h["tau"][pool] - h["tau_fit"][pool]) / h["tau_fit"][pool] < tol)


def _draw(K, seed, mu=-2.0, tau=0.8, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    truth = rng.normal(mu, tau, K)
    return truth + rng.normal(0.0, sigma, K), np.arange(K) < K // 2


def test_a_recovers_mu_and_tau_with_half_the_members_informed():
    K, mu_true, tau_true = 60, -2.0, 0.8
    d, informed = _draw(K, 5)
    _, out = _run(d, SIGMA, informed)
    mu, tau = out["values"]["c_k"]
    z = out["theta"]
    assert out["status"] != "empirical_bayes_floor" and out["iterations"] <= 20 and _settled(out)
    assert abs(mu - mu_true) <= 3 * tau_true / math.sqrt(K)
    assert abs(tau - tau_true) / tau_true <= 0.30
    assert np.all(np.abs(z[informed] - d[informed]) <= 0.02 * np.abs(d[informed] - mu) + 1e-3)
    assert np.all(np.abs(z[~informed] - mu) < 0.05)


def test_b_all_uninformed_stays_at_the_hyperprior_mode():
    K = 20
    _, out = _run(np.zeros(K), SIGMA, np.zeros(K, bool))
    mu, tau = out["values"]["c_k"]
    assert out["status"] == "converged"
    assert 1.0 / 1.5 <= tau <= 1.5  # hyperprior mode of ln tau: tau0 = 1
    assert math.isclose(mu, 0.5 * (math.log(LO) + math.log(HI)), abs_tol=0.05)  # nothing moves it


def test_c_strong_outlier_stays_inside_its_data_only_interval():
    d, informed = _draw(40, 7)
    d = d.copy()
    d[0] = -2.0 + 4 * 0.8
    sigma = np.full(40, SIGMA)
    sigma[0] = 0.01
    informed = informed.copy()
    informed[0] = True
    _, out = _run(d, sigma, informed)
    assert out["status"] != "empirical_bayes_floor" and _settled(out)
    assert abs(out["theta"][0] - d[0]) <= 1.96 * 0.01


@pytest.mark.parametrize("K", [10, 50, 200])
def test_d_scaling_and_hvp_cg_matches_the_exact_hessian(K):
    d, informed = _draw(K, 11)
    prior, objective, inner = _problem(d, SIGMA, informed)
    values = prior.initial_pool_values()
    exact = inner(values, np.zeros(K), method="hessian")["V"]["c_k"]
    cg = inner(values, np.zeros(K), method="cg")["V"]["c_k"]
    np.testing.assert_allclose(cg, exact, rtol=1e-6)
    s2 = SIGMA ** 2
    tau2 = values["c_k"][1] ** 2
    np.testing.assert_allclose(exact[informed], 1 / (1 / s2 + 1 / tau2), rtol=1e-6)
    np.testing.assert_allclose(exact[~informed], tau2, rtol=1e-6)
    t0 = time.perf_counter()
    _, out = _run(d, SIGMA, informed)
    wall = time.perf_counter() - t0
    mu, tau = out["values"]["c_k"]
    print(f"K={K}: status={out['status']} iterations={out['iterations']} mu={mu:.4f} tau={tau:.4f} "
          f"tau_rel_error={abs(tau - 0.8) / 0.8:.3f} wall_per_iteration={wall / out['iterations']:.3f}s")
    assert out["status"] != "empirical_bayes_floor" and _settled(out)


def test_e_group_with_one_member_raises():
    from networkmodel.priors import PriorSpecError

    with pytest.raises(PriorSpecError, match="at least two"):
        _small({"c_k": {"pooling": "empirical_bayes"}}, fixed=[False, True, True] + [False] * 4)


def test_tf_scale_pooling_is_refused_and_pooling_needs_lognormal():
    from networkmodel.priors import PriorSpecError

    with pytest.raises(PriorSpecError, match="single parameter"):
        _small({"tf_scale": {"family": "lognormal", "center": 1.0, "width": 1.0, "pooling": "fixed_tau"}})
    with pytest.raises(PriorSpecError, match="lognormal"):
        _small({"D_i": {"family": "normal", "pooling": "empirical_bayes"}})


def test_fixed_tau_for_another_group_has_its_own_hyperparameter(tmp_path):
    from networkmodel.priors import Prior

    pr = _small({"D_i": {"pooling": "fixed_tau"}, "c_k": {"pooling": "fixed_tau", "tau": 0.5}})
    assert [h["parameter"] for h in pr.hyper_rows] == ["c_k_hyper[mu]", "D_i_hyper[mu]"]
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    m = np.array([0.4, 0.07])
    expected = 0.0
    for (ks, tau, hm, h) in ((range(0, 3), 0.5, m[0], pr.hyper_rows[0]), (range(3, 6), 1.0, m[1], pr.hyper_rows[1])):
        mu = math.log(hm)
        expected += sum(((math.log(x[k]) - mu) / tau) ** 2 for k in ks) + ((mu - h["center"]) / h["width"]) ** 2
    assert math.isclose(float(pr.term(x, m)), KAPPA * expected, rel_tol=1e-12)
    pr.to_csv(tmp_path / "p.csv")
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n_hyper == 2 and math.isclose(float(back.term(x, m)), float(pr.term(x, m)), rel_tol=1e-12)


def test_group_by_makes_one_pool_per_subgroup(tmp_path):
    (tmp_path / "sub.csv").write_text("entity,subgroup\nK0,tyr\nK1,tyr\n")
    pr = _small({"c_k": {"pooling": "fixed_tau", "group_by": "sub.csv"}, "D_i": {"pooling": "empirical_bayes"}},
                spec_path=tmp_path / "priors.toml")
    assert [h["parameter"] for h in pr.hyper_rows] == ["c_k_hyper[tyr][mu]", "c_k_hyper[default][mu]"]
    assert [r["pool"] for r in pr.rows[:3]] == ["c_k:tyr", "c_k:tyr", "c_k:default"]
    assert list(pr.pools("empirical_bayes")) == ["D_i"]


def test_empirical_bayes_values_enter_as_a_fixed_lognormal_and_round_trip(tmp_path):
    from networkmodel.priors import Prior

    pr = _small({"D_i": {"pooling": "empirical_bayes"}})
    assert pr.n_hyper == 0  # nothing on the tail of theta
    mu0, tau0 = pr.initial_pool_values()["D_i"]
    assert math.isclose(mu0, 0.5 * (math.log(1e-4) + math.log(10.0))) and tau0 == 1.0
    set_ = pr.with_pool_values({"D_i": (-3.0, 0.4)})
    for r in set_.rows[3:6]:
        assert math.isclose(r["center"], math.exp(-3.0)) and r["width"] == 0.4
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    diff = sum(((math.log(x[k]) + 3.0) / 0.4) ** 2 - ((math.log(x[k]) - math.log(pr.rows[k]["center"])) /
                                                       pr.rows[k]["width"]) ** 2 for k in range(3, 6))
    assert math.isclose(float(set_.term(x)) - float(pr.term(x)), KAPPA * diff, rel_tol=1e-10)
    set_.to_csv(tmp_path / "p.csv")
    assert "D_i_pool[mu]" in (tmp_path / "p.csv").read_text()
    back = Prior.from_csv(tmp_path / "p.csv")
    assert back.n == 7 and back.n_hyper == 0
    assert math.isclose(float(back.term(x)), float(set_.term(x)), rel_tol=1e-12)


def test_without_pooling_the_resolved_file_is_unchanged(tmp_path):
    _small({}).to_csv(tmp_path / "p.csv")
    assert "pool_id" not in (tmp_path / "p.csv").read_text().splitlines()[0]


def test_floor_is_a_failure_and_members_without_a_variance_are_left_out_of_tau():
    from networkmodel.empirical_bayes import pool_update, run_empirical_bayes

    mu, tau, n_used = pool_update(np.array([-1.0, 1.0, 5.0]), np.array([0.5, 0.5, np.nan]))
    assert math.isclose(mu, 5.0 / 3) and n_used == 2

    def inner(values, z0):  # all members identical and sharp: tau runs to zero
        return {"theta": z0, "objective": 1.0, "ln_members": {"g": np.zeros(500)}, "V": {"g": np.full(500, 1e-12)}}

    out = run_empirical_bayes({"g": (0.0, 1.0)}, inner, theta0=np.zeros(1))
    assert out["status"] == "empirical_bayes_floor"


def test_not_converged_is_reported():
    from networkmodel.empirical_bayes import run_empirical_bayes

    calls = []

    def inner(values, z0):
        calls.append(1)
        return {"theta": z0, "objective": float(len(calls)), "ln_members": {"g": np.array([-1.0, 1.0])},
                "V": {"g": np.array([0.1, 0.1])}}

    out = run_empirical_bayes({"g": (0.0, 1.0)}, inner, theta0=np.zeros(1), max_iter=3)
    assert out["status"] == "empirical_bayes_not_converged" and out["iterations"] == 3 == len(calls)
    assert len(out["history"]) == 3 and {"mu", "tau", "objective", "V"} <= set(out["history"][0])


def test_non_positive_definite_hessian_is_an_error():
    from networkmodel.empirical_bayes import EmpiricalBayesError, ln_variances

    with pytest.raises(EmpiricalBayesError, match="positive definite"):
        ln_variances(lambda z: z[0] ** 2 - z[1] ** 2, np.zeros(2), ln_theta=lambda z: z, members=np.arange(2),
                     free=np.ones(2, bool), kappa=1.0)


def test_variances_of_members_that_are_not_free_are_nan_and_use_the_chain_rule():
    import jax
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import ln_variances

    z = np.array([0.3, -0.2, 0.0])
    f = lambda x: jnp.sum(jnp.array([2.0, 4.0, 0.0]) * (x - z) ** 2)  # noqa: E731
    V = ln_variances(f, z, ln_theta=lambda x: jnp.log(jax.nn.softplus(x)), members=np.arange(3),
                     free=np.array([True, True, False]), kappa=0.5)
    chain = (1 / (1 + np.exp(-z))) / np.log1p(np.exp(z))
    np.testing.assert_allclose(V[:2], chain[:2] ** 2 * np.array([1 / 4.0, 1 / 8.0]), rtol=1e-12)
    assert np.isnan(V[2])


@pytest.mark.xfail(strict=True, reason="POOLING_GENERAL: runner glue not implemented yet")
def test_fit_pools_runs_the_none_fit_first_then_the_outer_loop(tmp_path):
    """The runner glue: run 0 uses the independent ("none") prior and gives the baseline for the shrinkage; each outer
    iteration refits with the pool prior fixed, warm-started from the previous optimum."""
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import fit_pools

    d, informed = _draw(12, 3)
    prior = _c_k_prior(12)
    starts = []

    class Problem:
        def __init__(self, pr):
            self.pr = pr

        def objective(self, z):
            data = jnp.sum(jnp.where(informed, ((z - d) / SIGMA) ** 2, 0.0))
            return KAPPA * data + self.pr.term(jnp.exp(z))

    def fit(problem, theta_start, label):
        starts.append((label, np.array(theta_start)))
        res = minimize(lambda z: float(problem.objective(jnp.asarray(z))), theta_start, method="L-BFGS-B",
                       jac=lambda z: np.asarray(jax.grad(problem.objective)(jnp.asarray(z))),
                       options={"gtol": 1e-12, "ftol": 1e-16, "maxiter": 5000})
        return res.x, float(res.fun)

    import jax

    out = fit_pools(prior, Problem, fit, theta0=np.zeros(12), lower=np.full(12, math.log(LO)),
                    upper=np.full(12, math.log(HI)), fixed=np.zeros(12, bool), kappa=KAPPA,
                    ln_theta=lambda z: z)
    assert starts[0][0] == "none" and starts[1][0] == "iter_01"
    np.testing.assert_array_equal(starts[1][1], starts[0][1] * 0 + out["theta_none"])
    assert starts[2][1].shape == (12,) and not np.array_equal(starts[2][1], starts[1][1])
    mu, tau = out["prior"].initial_pool_values()["c_k"]
    assert math.isclose(mu, out["record"]["pools"]["c_k"]["mu"]) and math.isclose(tau, out["record"]["pools"]["c_k"]["tau"])
    shrink = out["record"]["pools"]["c_k"]["shift_vs_none"]
    assert set(shrink) == {f"c_k[K{k}]" for k in range(12)}
    k = int(np.flatnonzero(~informed)[0])  # uninformed: from its independent centre to mu-hat
    assert math.isclose(shrink[f"c_k[K{k}]"], out["theta"][k] - out["theta_none"][k], abs_tol=1e-12)
    assert out["record"]["status"] in ("converged", "empirical_bayes_not_converged")
    assert out["record"]["history"][0]["wall_s"] >= 0.0


@pytest.mark.xfail(strict=True, reason="POOLING_GENERAL: runner glue not implemented yet")
def test_independent_prior_is_the_none_prior():
    pr = _small({"D_i": {"pooling": "empirical_bayes"}})
    none = _small({})
    x = np.array([0.2, 0.05, 1.5, 0.3, 0.02, 0.1, 1.0])
    assert float(pr.independent().term(x)) == float(none.term(x))
