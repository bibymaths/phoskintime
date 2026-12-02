"""LK-1 profile fix (N30): networkmodel.profile_walk. The continuation walk finds a valley the legacy walk misses;
on a convex problem both give the exact profile. End-to-end LK-1 runner case gated by PHOSKINTIME_E2E=1."""
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402


def _two_basins(th, tau=0.05):
    a, b = th[0], th[1]
    f1 = 1.0 + a ** 2 + 4.0 * (b - 1.0) ** 2
    f2 = (a - 2.0) ** 2 + 4.0 * (b + 1.0) ** 2
    return -tau * jnp.logaddexp(-f1 / tau, -f2 / tau)


def test_continuation_finds_the_valley_the_legacy_walk_misses():
    from networkmodel.profile_walk import walk_profile

    lo, hi = np.array([-3.0, -3.0]), np.array([3.0, 3.0])
    grid = {"below": [], "above": [0.5, 1.0, 1.5, 2.0, 2.5]}
    kw = dict(theta_hat=np.array([2.0, -1.0]), f_ref=1.0, threshold=1.92, optimizer="lbfgsb")
    legacy = walk_profile(_two_basins, lo, hi, np.zeros(2, bool), 0, np.array([0.0, 1.0]), grid, method="legacy", **kw)
    cont = walk_profile(_two_basins, lo, hi, np.zeros(2, bool), 0, np.array([0.0, 1.0]), grid,
                        method="continuation", **kw)
    exact = [min(1.0 + a ** 2, (a - 2.0) ** 2) for a in grid["above"]]
    got_legacy = [r["objective_value"] for r in legacy]
    got_cont = [r["objective_value"] for r in sorted(cont, key=lambda r: r["grid_index"])]
    assert got_cont == pytest.approx(exact, abs=1e-3)
    assert got_legacy[1] > exact[1] + 0.5  # a = 1: the legacy walk stays in the upper basin
    assert {r["start_candidate"] for r in cont} & {"theta_hat", "envelope"}


def test_both_walks_give_the_exact_profile_of_a_convex_problem():
    from networkmodel.profile_walk import walk_profile

    Q = jnp.asarray([[2.0, 0.6], [0.6, 1.0]])
    f = lambda th: 0.5 * th @ Q @ th  # noqa: E731
    lo, hi = np.full(2, -5.0), np.full(2, 5.0)
    grid = {"below": [-1.0, -2.0], "above": [1.0, 2.0]}
    exact = {a: 0.5 * a * a * (2.0 - 0.36) for a in (-2.0, -1.0, 1.0, 2.0)}  # Schur complement
    for method in ("legacy", "continuation"):
        rows = walk_profile(f, lo, hi, np.zeros(2, bool), 0, np.zeros(2), grid, method=method, optimizer="lbfgsb")
        for r in rows:
            assert r["objective_value"] == pytest.approx(exact[r["grid_value"]], abs=1e-8)


def test_early_stop_per_side():
    from networkmodel.profile_walk import walk_profile

    f = lambda th: th[0] ** 2 + th[1] ** 2  # noqa: E731
    rows = walk_profile(f, np.full(2, -9.0), np.full(2, 9.0), np.zeros(2, bool), 0, np.zeros(2),
                        {"below": [], "above": [1.0, 2.0, 3.0, 4.0, 5.0]}, method="continuation", f_ref=0.0,
                        threshold=1.0, stop_after=2, optimizer="lbfgsb")
    assert [r["grid_value"] for r in rows] == [1.0, 2.0]  # 1 and 4 are >= 1: two in a row, the side stops


E2E = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                         reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


@E2E
def test_log_fc_gaussian_run_end_to_end(tmp_path):
    """The runner fits the synthetic network under observation_model log_fc_gaussian with priors_likelihood.toml and
    records sigma per modality; the rebuild (profile/posterior workers) gives the fit's objective."""
    import json
    from pathlib import Path

    from tests.synthetic_network import rebuild, run_networkmodel

    prior = Path(__file__).resolve().parents[1] / "priors_likelihood.toml"
    out, conf, rc = run_networkmodel(tmp_path / "lk1", until_payload=True,
                                     flags=["--observation-model", "log_fc_gaussian", "--prior-file", str(prior),
                                            "--profile-method", "continuation", "--n-eff-rule", "autocorrelation"])
    assert rc == 0, (tmp_path / "lk1" / "run.log").read_text()[-4000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["effective_settings"]["options"]["observation_model"] == "log_fc_gaussian"
    assert "log likelihood" in meta["effective_settings"]["loss_function"]
    rb = rebuild(out, conf, tmp_path / "lk1")
    assert np.isfinite(rb["objective_at_theta0"])
