"""N26(b) (owner DECISIONS_M2 2b): one fresh L-BFGS-B restart (new memory) from any near_converged stop.
"near_converged" keeps its meaning (optimizer stall); the result records the status and KKT before the restart."""
import numpy as np
import pytest

import networkmodel.optimizers as opt



def _quadratic():
    import jax.numpy as jnp

    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()
    target = np.array([0.3, -0.2, 0.5])
    return (lambda x: 0.5 * jnp.sum((jnp.asarray(x) - target) ** 2)), target


def _fake_runs(target, offsets, monkeypatch):
    """Replace the scipy call: run k returns target + offsets[k] (KKT residual = |offset|_inf here)."""
    calls = []

    def fake(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, log):
        k = len(calls)
        calls.append(np.asarray(theta0, float).copy())
        th = target + offsets[k]
        val = float(objective(th))
        return th, None, val, "not_converged", f"CONVERGENCE: REL_REDUCTION (fake {k})", 10 + k, 20 + k, 20 + k, 1.0 + k, \
            dict(crit)

    monkeypatch.setattr(opt, "_run_lbfgsb", fake)
    return calls


def test_near_converged_stop_is_restarted_once_from_its_end_point(monkeypatch):
    f, target = _quadratic()
    calls = _fake_runs(target, [np.array([5e-6, 0.0, 0.0]), np.zeros(3)], monkeypatch)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1], target + np.array([5e-6, 0.0, 0.0]))  # restart from the stall point
    assert res.status == "converged" and res.restarts == 1
    assert res.status_before_restart == "near_converged" and np.isclose(res.kkt_before_restart, 5e-6)
    assert res.iterations == 10 + 11 and res.n_fun_evals == 20 + 21 and res.wall_time_s == 1.0 + 2.0
    assert "restart" in res.stop_reason
    s = res.summary()
    assert s["restarts"] == 1 and s["status_before_restart"] == "near_converged"


def test_converged_and_not_converged_stops_are_not_restarted(monkeypatch):
    f, target = _quadratic()
    for off, status in ((np.zeros(3), "converged"), (np.array([1e-3, 0, 0]), "not_converged")):
        calls = _fake_runs(target, [off, np.zeros(3)], monkeypatch)
        res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
        assert len(calls) == 1 and res.status == status and res.restarts == 0


def test_only_one_restart_and_stall_status_kept(monkeypatch):
    f, target = _quadratic()
    calls = _fake_runs(target, [np.array([5e-6, 0, 0]), np.array([3e-6, 0, 0]), np.zeros(3)], monkeypatch)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert len(calls) == 2 and res.status == "near_converged" and res.restarts == 1
    assert np.isclose(res.kkt_residual, 3e-6)


def test_restart_never_returns_a_worse_point(monkeypatch):
    f, target = _quadratic()
    calls = _fake_runs(target, [np.array([5e-6, 0, 0]), np.array([0.0, 2e-5, 0])], monkeypatch)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert len(calls) == 2
    np.testing.assert_array_equal(res.theta, target + np.array([5e-6, 0, 0]))
    assert res.status == "near_converged" and "kept the stall point" in res.stop_reason


def test_projected_gradient_is_not_restarted(monkeypatch):
    f, _ = _quadratic()
    called = []
    monkeypatch.setattr(opt, "_run_lbfgsb", lambda *a, **k: called.append(1))
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="projected_gradient", maxiter=500)
    assert not called and res.restarts == 0


@pytest.mark.xfail(strict=True, reason="M3 review M3/M5/M6a")
def test_restart_that_raises_keeps_the_stall_point(monkeypatch):
    f, target = _quadratic()
    calls = []

    def fake(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, log):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("diffrax: max_steps reached at a trial point")
        th = target + np.array([5e-6, 0, 0])
        return th, None, float(objective(th)), "not_converged", "CONVERGENCE: REL_REDUCTION", 10, 20, 20, 1.0, dict(crit)

    monkeypatch.setattr(opt, "_run_lbfgsb", fake)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert len(calls) == 2 and res.status == "near_converged" and res.restarts == 1
    np.testing.assert_array_equal(res.theta, target + np.array([5e-6, 0, 0]))
    assert "restart failed" in res.stop_reason


@pytest.mark.xfail(strict=True, reason="M3 review M3/M5/M6a")
def test_restart_with_a_worse_class_keeps_the_stall_point(monkeypatch):
    """A lower objective whose class is worse (non-finite evaluations during the restart) does not replace the stall."""
    f, target = _quadratic()
    calls = []

    def fake(objective, theta0, lower, upper, fixed_mask, fixed_values, crit, log):
        calls.append(1)
        th = target + (np.array([5e-6, 0, 0]) if len(calls) == 1 else np.zeros(3))
        reason = "CONVERGENCE" if len(calls) == 1 else "ABNORMAL; 3 non-finite evaluations"
        return th, None, float(objective(th)), "not_converged", reason, 10, 20, 20, 1.0, dict(crit)

    monkeypatch.setattr(opt, "_run_lbfgsb", fake)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert res.status == "near_converged"
    np.testing.assert_array_equal(res.theta, target + np.array([5e-6, 0, 0]))
    assert "worse class" in res.stop_reason


@pytest.mark.xfail(strict=True, reason="M3 review M3/M5/M6a")
def test_restart_policy_is_recorded_and_can_be_switched_off(monkeypatch):
    f, target = _quadratic()
    calls = _fake_runs(target, [np.array([5e-6, 0, 0]), np.zeros(3)], monkeypatch)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb", restart_on_stall=False)
    assert len(calls) == 1 and res.restarts == 0 and res.criteria["restart_on_stall"] == 0
    calls = _fake_runs(target, [np.array([5e-6, 0, 0]), np.zeros(3)], monkeypatch)
    res = opt.minimize_bounded(f, np.zeros(3), -np.ones(3), np.ones(3), optimizer="lbfgsb")
    assert res.criteria["restart_on_stall"] == 1
    assert opt.lbfgsb_criteria()["restart_on_stall"] == 1
