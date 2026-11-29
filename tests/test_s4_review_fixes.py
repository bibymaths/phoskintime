"""Fixes from the independent S4 review (.mx/reports/S4_pooling_checkpoint-review.md)."""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

import networkmodel.BayesianInference as bi
from tests.test_pooling_general import _c_k_prior, _small
from tests.test_profile_checkpoint import _run, _setup

xfail = pytest.mark.xfail(strict=True, reason="S4 review: not fixed yet")


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


@xfail
def test_m1_fixed_rows_of_an_old_fixed_tau_file_stay_out_of_the_pool(tmp_path):
    from networkmodel.priors import Prior

    pr = _small({"c_k": {"pooling": "fixed_tau"}})
    pr.to_csv(tmp_path / "p.csv")
    with (tmp_path / "p.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:  # the old format: no pool_id; a fixed member keeps pooling = fixed_tau
        r.pop("pool_id")
        if r["parameter"] == "c_k[K0]":
            r["fixed"] = "True"
    with (tmp_path / "old.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    back = Prior.from_csv(tmp_path / "old.csv")
    assert list(back.pools("fixed_tau").values()) == [[1, 2]]


@xfail
def test_m2_pseudo_observations_other_than_one_are_refused():
    from networkmodel.empirical_bayes import EmpiricalBayesError, fit_pools

    prior = _c_k_prior(4)
    with pytest.raises(EmpiricalBayesError, match="pseudo_observations"):
        fit_pools(prior, None, None, theta0=np.zeros(4), lower=np.zeros(4), upper=np.ones(4), fixed=None,
                  kappa=prior.strength / 4.0, ln_theta=lambda z: z)


@xfail
def test_m3_a_failed_laplace_step_keeps_the_record():
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import EmpiricalBayesError, fit_pools

    prior = _c_k_prior(2)

    class Problem:
        def __init__(self, pr):
            pass

        def objective(self, z):
            return z[0] ** 2 - z[1] ** 2  # indefinite

    with pytest.raises(EmpiricalBayesError) as exc:
        fit_pools(prior, Problem, lambda problem, th, label: (th, 1.0), theta0=np.zeros(2), lower=-np.ones(2),
                  upper=np.ones(2), fixed=None, kappa=prior.strength, ln_theta=lambda z: z)
    rec = exc.value.record
    assert rec["status"] == "empirical_bayes_failed" and "positive definite" in rec["error"]
    assert rec["history"] == [] and rec["none_objective"] == 1.0
    assert jnp is not None


@xfail
def test_m3_a_floored_run_reports_status_and_history():
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import EmpiricalBayesError, fit_pools

    K = 500
    prior = _c_k_prior(K)

    class Problem:
        def __init__(self, pr):
            pass

        def objective(self, z):
            return 1e12 * jnp.sum(z * z)  # all members identical and sharp

    with pytest.raises(EmpiricalBayesError, match="floor") as exc:
        fit_pools(prior, Problem, lambda problem, th, label: (np.zeros(K), 1.0), theta0=np.zeros(K),
                  lower=-np.ones(K), upper=np.ones(K), fixed=None, kappa=prior.strength, ln_theta=lambda z: z)
    assert exc.value.record["status"] == "empirical_bayes_floor" and exc.value.record["history"]


@xfail
def test_m7_checkpoint_is_not_reused_after_a_package_change(tmp_path, monkeypatch):
    from networkmodel import profile_checkpoint

    _setup(tmp_path)
    _run(tmp_path, monkeypatch, [])
    monkeypatch.setattr(profile_checkpoint, "software_versions", lambda: {"diffrax": "999"})
    launched = []
    _run(tmp_path, monkeypatch, launched)
    assert launched == [-1, 0, 1, 2]


@xfail
def test_m8_an_input_changed_while_a_worker_ran_is_not_checkpointed(tmp_path, monkeypatch):
    from tests.test_profile_checkpoint import _fake

    _setup(tmp_path)
    base = _fake(tmp_path, [])

    class P(base):
        def poll(self):
            if self.idx == 1:
                np.save(tmp_path / "posterior_payload" / "posterior_theta0.npy", np.array([9.0, 9.0]))
            return super().poll()

    monkeypatch.setattr(bi.subprocess, "Popen", P)
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    bi.run_profile_likelihood_standalone_processes(
        run_config_path=tmp_path / "posterior_payload" / "posterior_run_config.json", output_dir=tmp_path,
        parameter_indices=[0, 1], grid_size=2, max_workers=1)
    saved = sorted(p.name[:10] for p in (tmp_path / "profile_checkpoints").glob("param_*.json"))
    assert saved == ["param_0000"]


@xfail
def test_m9_a_profile_with_failed_points_is_run_again(tmp_path, monkeypatch):
    from tests.test_profile_checkpoint import _fake

    _setup(tmp_path)
    base = _fake(tmp_path, [])

    class P(base):
        def poll(self):
            rc = super().poll()
            if self.idx == 1:
                f = tmp_path / "profile_workers" / "param_0001" / "profile_likelihood_param_1.csv"
                f.write_text(f.read_text().replace(",True,converged,", ",False,failed,"))
            return rc

    monkeypatch.setattr(bi.subprocess, "Popen", P)
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    bi.run_profile_likelihood_standalone_processes(
        run_config_path=tmp_path / "posterior_payload" / "posterior_run_config.json", output_dir=tmp_path,
        parameter_indices=[0, 1], grid_size=2, max_workers=1)
    launched = []
    _run(tmp_path, monkeypatch, launched, indices=(0, 1))
    assert launched == [1]


@xfail
def test_a_stale_status_file_does_not_count_for_a_worker_that_died(tmp_path, monkeypatch):
    _setup(tmp_path)
    d = tmp_path / "profile_workers" / "param_0001"
    d.mkdir(parents=True)
    (d / "old.csv").write_text("parameter_name,parameter_index,objective_value\nold,1,1.0\n")
    (d / "profile_status.json").write_text(json.dumps({"parameter_index": 1, "success": True, "state": "complete",
                                                       "result_csv": str(d / "old.csv")}))
    from tests.test_profile_checkpoint import _fake

    base = _fake(tmp_path, [])

    class P(base):
        def poll(self):
            if self.idx == 1:
                self.returncode = 137  # killed before writing anything
                return 137
            return super().poll()

    monkeypatch.setattr(bi.subprocess, "Popen", P)
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    out = bi.run_profile_likelihood_standalone_processes(
        run_config_path=tmp_path / "posterior_payload" / "posterior_run_config.json", output_dir=tmp_path,
        parameter_indices=[0, 1], grid_size=2, max_workers=1)
    assert "old" not in set(out["summary"]["parameter_name"])


@xfail
def test_a_corrupt_checkpoint_is_recomputed(tmp_path, monkeypatch):
    _setup(tmp_path)
    _run(tmp_path, monkeypatch, [])
    next((tmp_path / "profile_checkpoints").glob("param_0001*.json")).write_text("{trunc")
    launched = []
    _run(tmp_path, monkeypatch, launched)
    assert launched == [1]


@xfail
def test_summary_order_follows_the_requested_indices_after_a_parallel_resume(tmp_path, monkeypatch):
    _setup(tmp_path)
    _run(tmp_path, monkeypatch, [], indices=(2,))
    from tests.test_profile_checkpoint import _fake

    monkeypatch.setattr(bi.subprocess, "Popen", _fake(tmp_path, []))
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    out = bi.run_profile_likelihood_standalone_processes(
        run_config_path=tmp_path / "posterior_payload" / "posterior_run_config.json", output_dir=tmp_path,
        parameter_indices=[0, 1, 2], grid_size=2, max_workers=3)
    assert list(out["worker_status"]["parameter_index"]) == [0, 1, 2]
    assert math.isfinite(out["summary"]["objective_value"].sum())
