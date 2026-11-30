"""A4 (final phase): the scipy-slsqp optimizer, the KinOpt/TFOpt acceptance record per start, the selection rule, and
multistart in worker processes (bit-identical to sequential; end-to-end part gated by PHOSKINTIME_E2E=1)."""
import os

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

TARGET = np.array([0.5, -2.0, 3.0, 1.0])
LOWER = np.array([-1.0, -1.0, -1.0, 1.0])
UPPER = np.array([1.0, 1.0, 2.0, 1.0])  # coordinate 3: a degenerate box (l = u)


def _quad(theta):
    return jnp.sum((theta - jnp.asarray(TARGET)) ** 2 * jnp.asarray([1.0, 2.0, 0.5, 1.0]))


def test_kkt_box_conditions():
    from networkmodel.optimizers import kkt_box

    x = np.array([0.0, -1.0, 2.0])
    lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 2.0])
    ok = kkt_box(np.array([0.0, 3.0, -4.0]), x, lo, hi)  # interior zero, lower active (g > 0), upper active (g < 0)
    assert ok["passed"] and ok["active_lower"] == 1 and ok["active_upper"] == 1
    bad = kkt_box(np.array([0.0, -3.0, 0.0]), x, lo, hi)  # descent direction into the box at the lower bound
    assert not bad["passed"]
    assert bad["conditions"]["stationarity"]["residual"] == pytest.approx(1.0)  # 3 / max(1, 3)
    interior = kkt_box(np.array([1e-7, 0.0, 0.0]), np.zeros(3), lo, hi)
    assert interior["passed"]  # 1e-7 <= 1e-5
    out = kkt_box(np.array([0.0]), np.array([1.5]), np.array([0.0]), np.array([1.0]))
    assert not out["conditions"]["primal feasibility"]["passed"]


def test_slsqp_reaches_the_projected_minimum_and_is_accepted():
    from networkmodel.optimizers import minimize_bounded

    res = minimize_bounded(_quad, np.zeros(4) + np.array([0, 0, 0, 1.0]), LOWER, UPPER, optimizer="scipy-slsqp")
    np.testing.assert_allclose(res.theta, [0.5, -1.0, 2.0, 1.0], atol=1e-7)
    assert res.success and res.accepted and res.kkt_passed and res.max_residual <= 1e-10
    assert res.status == "converged" and res.n_fun_evals and res.criteria["optimizer"] == "scipy-slsqp"
    assert res.theta[3] == 1.0  # degenerate box kept fixed


def test_slsqp_honours_the_fixed_mask():
    from networkmodel.optimizers import minimize_bounded

    mask = np.array([True, False, False, False])
    start = np.array([0.9, 0.0, 0.0, 1.0])
    res = minimize_bounded(_quad, start, LOWER, UPPER, optimizer="scipy-slsqp", fixed_mask=mask, fixed_values=start)
    assert res.theta[0] == 0.9 and res.accepted


def test_every_optimizer_records_the_acceptance_verdict():
    from networkmodel.optimizers import minimize_bounded

    res = minimize_bounded(_quad, np.array([0, 0, 0, 1.0]), LOWER, UPPER, optimizer="lbfgsb")
    assert set(res.kkt["conditions"]) == {"stationarity", "primal feasibility", "dual feasibility",
                                          "complementary slackness"}
    assert res.accepted == (res.success and res.max_residual <= 1e-10 and res.kkt_passed)


def test_selection_rule_slsqp_prefers_accepted_starts():
    from networkmodel.BayesianInference import select_best_start

    summary = pd.DataFrame({"start_id": [0, 1, 2], "success": [True, True, True],
                            "final_objective": [1.0, 0.5, 0.7], "accepted": [True, False, True]})
    assert select_best_start(summary, "scipy-slsqp") == (2, "accepted, lowest objective")
    assert select_best_start(summary, "lbfgsb") == (1, "lowest objective")  # unchanged rule
    none = summary.assign(accepted=False)
    assert select_best_start(none, "scipy-slsqp")[0] == 1


def test_thread_limited_env_is_restored():
    from networkmodel.multistart_workers import THREAD_ENV, thread_limited_env

    before = {k: os.environ.get(k) for k in (*THREAD_ENV, "XLA_FLAGS")}
    with thread_limited_env(1):
        assert all(os.environ[k] == "1" for k in THREAD_ENV)
        assert "intra_op_parallelism_threads=1" in os.environ["XLA_FLAGS"]
    assert {k: os.environ.get(k) for k in (*THREAD_ENV, "XLA_FLAGS")} == before


def test_config_accepts_scipy_slsqp(tmp_path):
    from config_loader import load_config_toml

    conf = tmp_path / "c.toml"
    conf.write_text('[networkmodel]\noptimizer = "scipy_slsqp"\nslsqp_ftol = 1e-11\n', encoding="utf-8")
    cfg = load_config_toml(conf)
    assert cfg.optimizer == "scipy-slsqp" and cfg.options["slsqp_ftol"] == 1e-11


E2E = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                         reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


@E2E
def test_processes_bit_identical_to_sequential(tmp_path):
    """Two runner runs on the synthetic network with scipy-slsqp, 2 starts: sequential (cores 1) and in 2 worker
    processes; every start's parameters, objective and acceptance record must be identical."""
    from tests.synthetic_network import run_networkmodel

    out = {}
    for name, flags in (("seq", ["--cores", "1"]), ("proc", ["--cores", "2", "--multistart-parallel", "processes"])):
        o, _conf, rc = run_networkmodel(tmp_path / name, flags=["--optimizer", "scipy-slsqp", *flags])
        assert rc == 0, (tmp_path / name / "run.log").read_text()[-4000:]
        out[name] = (pd.read_csv(o / "optimization" / "multistart_parameters.csv"),
                     pd.read_csv(o / "optimization" / "multistart_summary.csv"))
    pd.testing.assert_frame_equal(out["seq"][0], out["proc"][0], check_exact=True)
    cols = ["start_id", "final_objective", "accepted", "kkt_stationarity", "max_residual", "number_of_iterations"]
    pd.testing.assert_frame_equal(out["seq"][1][cols], out["proc"][1][cols], check_exact=True)
