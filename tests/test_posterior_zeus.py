"""The zeus MCMC posterior (phoskintime.networkmodel.uncertainty.posterior_zeus; UPSTREAM_ZEUS_MCMC_PLAN sections 1, 3 and 8).

- the target is −objective at θ = exp ℓ: a normal density on ℓ comes back exactly, with no Jacobian term (Σℓ);
  −∞ outside the ln bounds;
- runs whose objective is not a log-density are refused (legacy data term; a "penalty" prior);
- zeus recovers the mean and sd of a known Gaussian (Monte Carlo error); split-R̂ ≈ 1 for matching chains;
- end to end (PHOSKINTIME_E2E=1): a synthetic log-model run with [networkmodel.posterior] method = "mcmc" writes
  mcmc/<protein>/ (samples, summary, Laplace comparison, diagnostics, corner plot); a rerun continues the chains in a
  new segment; mpiexec -n 2 runs the two chains in parallel (skipped without mpiexec).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import parameterisation as P
from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

MU = np.array([-1.0, 0.5, 2.0])
SD = np.array([0.3, 0.2, 0.5])


class GaussianProblem:
    """A stand-in problem whose objective is a normal density on ℓ = ln θ (in PhosKinTime's raw coordinates)."""

    def __init__(self):
        self.parameter_names = ["A_i[G]", "B_i[G]", "c_k[K]"]
        self.theta_hat = np.asarray(P.to_raw_np(np.exp(MU)), float)
        self.lower = np.asarray(P.to_raw_np(np.exp(MU - 3.0)), float)
        self.upper = np.asarray(P.to_raw_np(np.exp(MU + 3.0)), float)
        self.fixed_mask = np.zeros(3, bool)
        self.sys = SimpleNamespace(observation_model="log_fc_gaussian")
        self.prior = SimpleNamespace(active=True, mode="likelihood", n_hyper=0)

    def value(self, raw):
        ell = np.log(np.asarray(P.to_physical_np(np.asarray(raw, float)), float))
        return float(0.5 * np.sum(((ell - MU) / SD) ** 2))


@pytest.fixture
def gaussian(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    key = str(run.resolve())
    pz._CACHE[key] = GaussianProblem()
    yield run
    pz._CACHE.pop(key, None)
    pz._CACHE.pop(("layout", str(run)), None)


def test_the_target_is_minus_the_objective_without_a_jacobian(gaussian):
    target = pz.LogPosterior(gaussian, [0, 1, 2])
    rng = np.random.default_rng(0)
    for _ in range(20):
        ell = MU + rng.normal(0, 1, 3) * SD
        expected = -0.5 * np.sum(((ell - MU) / SD) ** 2)  # no + Σℓ (KNOWN_ISSUES V28)
        assert target(ell) == pytest.approx(expected, rel=1e-10, abs=1e-10)
    assert target(MU + np.array([3.5, 0, 0])) == -np.inf  # outside the ln bounds
    assert target(np.array([np.nan, 0, 0])) == -np.inf


def test_runs_whose_objective_is_not_a_log_density_are_refused():
    prob = GaussianProblem()
    pz.check_allowed(prob)
    prob.sys.observation_model = "linear_fc_mse"
    with pytest.raises(ValueError, match="N6"):
        pz.check_allowed(prob)
    prob = GaussianProblem()
    prob.prior.mode = "penalty"
    with pytest.raises(ValueError, match="regulariser"):
        pz.check_allowed(prob)


def test_zeus_recovers_a_known_gaussian(gaussian, tmp_path):
    from phoskintime.networkmodel.run.sections import MCMC

    settings = {k: v.default for k, v in MCMC.items()}
    settings.update(min_steps=600, max_steps=1500, checkpoint_every=100, light_mode=True)
    target = pz.LogPosterior(gaussian, [0, 1, 2])
    np.random.seed(1)
    X0, Z0 = pz.start_ball(target, MU, np.diag(SD ** 2), MU - 3, MU + 3, 12, 0.1, np.random.default_rng(1))
    folder = tmp_path / "chains"
    folder.mkdir()
    pz.run_chain(target, folder, 0, X0=X0, Z0=Z0, nwalkers=12, settings=settings)
    x, _ = pz.read_chain(folder, 0)
    flat = x[x.shape[0] // 2:].reshape(-1, 3)
    np.testing.assert_allclose(flat.mean(axis=0), MU, atol=0.1 * SD.max() * 3)
    np.testing.assert_allclose(flat.std(axis=0), SD, rtol=0.15)


def test_split_rhat_is_one_for_matching_chains_and_large_for_shifted_ones():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(400, 8, 2)), rng.normal(size=(400, 8, 2))
    assert np.all(np.abs(pz.split_rhat([a, b]) - 1) < 0.05)
    assert np.all(pz.split_rhat([a, b + 3.0]) > 1.5)


# ------------------------------------------------------------------------------------------------------- end to end
e2e = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner run: PHOSKINTIME_E2E=1")
SMALL = {"proteins": '["A"]', "min_steps": 100, "max_steps": 200, "checkpoint_every": 50, "walkers_per_dim": 2}


@e2e
def test_the_runner_samples_with_zeus_and_resumes(tmp_path):
    from tests.synthetic_network import ROOT, run_networkmodel

    out, conf, rc = run_networkmodel(
        tmp_path, flags=["--seed", "3", "--observation-model", "log_fc_gaussian", "--prior-file",
                         str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "mcmc"],
        settings={"n_starts": 2, "laplace_draws": 100, **SMALL})
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    job = out / "mcmc" / "A"
    for f in ("posterior_samples.csv", "posterior_summary.csv", "laplace_vs_mcmc.csv", "diagnostics.json",
              "corner.pdf", "corner.png", "state.json", "chain_0_seg0.h5", "chain_1_seg0.h5"):
        assert (job / f).is_file(), f
    summary = pd.read_csv(job / "posterior_summary.csv")
    assert {"ess", "act", "split_r"} <= set(summary.columns) and len(summary) == 7
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["posterior_mcmc"]["A"]["steps_per_chain"] == [200, 200]
    assert meta["effective_settings"]["posterior"]["method"] == "mcmc"
    # the run's bundle (log model: σ_m parameters without a group) carries the MCMC summaries
    import zipfile

    bundles = list(out.glob("*.pkt.zip"))
    assert bundles, "the run bundle was not written"
    names = zipfile.ZipFile(bundles[0]).namelist()
    assert any(n.endswith("provenance/mcmc/A/posterior_summary.csv") for n in names)

    # MPI: two processes, one chain each, on a copy of the run (skipped without mpiexec)
    if shutil.which("mpiexec") is None:
        return
    copy = tmp_path / "copy"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("mcmc"))
    done = subprocess.run(["mpiexec", "--oversubscribe", "-n", "2", sys.executable, "-m", "phoskintime.networkmodel.uncertainty.posterior_zeus",
                           "--run", str(copy), "--conf", str(conf)], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)})
    assert done.returncode == 0, done.stderr[-3000:]
    assert (copy / "mcmc" / "A" / "chain_0_seg0.h5").is_file() and (copy / "mcmc" / "A" / "chain_1_seg0.h5").is_file()


def test_the_laplace_comparison_of_a_protein_job_is_the_conditional_normal():
    """Scope "protein" samples p(ℓ_J | ℓ_K = ℓ̂_K): its Laplace counterpart is the conditional normal (Schur complement),
    narrower than the joint marginal when J and K are correlated."""
    names = ["A_i[G]", "B_i[G]", "c_k[K]"]
    lay = pz.Layout(names, np.array([0.1, 0.2, 0.3]), np.full(3, -5.0), np.full(3, 5.0), np.ones(3, bool), np.zeros(3))
    mu = np.array([0.0, 0.0, 0.0])
    cov = np.array([[1.0, 0.0, 0.8], [0.0, 1.0, 0.0], [0.8, 0.0, 1.0]])
    m, c, form = pz.conditional_laplace(mu, cov, [0, 1], lay)
    assert form == "conditional"
    np.testing.assert_allclose(c, [[1 - 0.64, 0.0], [0.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(m, [0.8 * 0.3, 0.0], atol=1e-12)
    m, c, form = pz.conditional_laplace(mu, cov, [0, 1, 2], lay)
    assert form == "joint"
    np.testing.assert_allclose(c, cov)


# ------------------------------------------------------------------------------------------- backend = "core" density
def _run_problem(tmp_path, monkeypatch, *extra):
    """The synthetic network's problem, its PEtab v1 export where a fit writes it, and θ̂ = the start."""
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from tests.test_problem import build_synthetic

    run, problem, _ = build_synthetic(tmp_path, monkeypatch, extra=["--observation-model", "log_fc_gaussian", *extra],
                                      prior_file="priors_likelihood.toml")
    problem.theta_hat = np.asarray(problem.theta_start, float)
    export_problem(problem, problem.theta_hat, run / fs.PETAB_V1, eff=load_run_settings(run), log_parameters=True)
    key = str(run.resolve())
    monkeypatch.setitem(pz._CACHE, key, problem)
    for name in ("layout", "core"):
        pz._CACHE.pop((name, key), None)
    return run.resolve(), problem, pz.layout(problem)


@pytest.mark.parametrize("noise", ["estimated", "fixed"])
def test_the_cores_log_density_is_the_runs_objective(tmp_path, monkeypatch, noise):
    pytest.importorskip("phoskintime_core")
    run, problem, lay = _run_problem(tmp_path, monkeypatch, "--noise-sigma", noise)
    index = [i for i, free in enumerate(lay.free) if free]
    assert any(lay.names[i].startswith("sigma[") for i in index) == (noise == "estimated")
    today, core = pz.LogPosterior(run, index), pz.LogPosterior(run, index, core=True, threads=2)
    rng = np.random.default_rng(3)
    lo, hi = lay.lower[index], lay.upper[index]
    ells = np.clip(lay.ell_hat[index] + 0.2 * rng.standard_normal((6, len(index))), lo, hi)
    ells[4, 0], ells[5, 0] = hi[0] + 1.0, np.nan  # no density
    want, got = today(ells), core(ells)
    assert np.all(np.isneginf(got[4:])) and np.all(np.isneginf(want[4:]))
    np.testing.assert_allclose(got[:4], want[:4], rtol=1e-6)
    assert core(ells[1]) == got[1]  # one point has the bits of its row in the batch


def test_a_short_seeded_chain_is_the_same_on_the_core(tmp_path, monkeypatch):
    """One seed gives both targets the same start and zeus streams, so the proposals are identical while every accept
    decision agrees; the chains are then equal."""
    pytest.importorskip("phoskintime_core")
    from phoskintime.networkmodel.run.sections import MCMC

    run, problem, lay = _run_problem(tmp_path, monkeypatch)
    index = pz.job_index(lay, problem.idx, str(problem.idx.proteins[0]), "protein")[:3]
    settings = {k: v.default for k, v in MCMC.items()}
    settings.update(min_steps=20, max_steps=20, checkpoint_every=20)
    d, chains = len(index), {}
    for core in (False, True):
        target = pz.LogPosterior(run, index, core=core)
        rng = np.random.default_rng(5)
        X0, Z0 = pz.start_ball(target, lay.ell_hat[index], np.eye(d) * 0.01, lay.lower[index], lay.upper[index],
                               2 * d, 1.0, rng)
        folder = tmp_path / f"chain_{core}"
        folder.mkdir()
        pz.run_chain(target, folder, 0, X0=X0, Z0=Z0, nwalkers=2 * d, settings=settings, rng=rng)
        chains[core] = pz.read_chain(folder, 0)
    assert chains[False][0].shape == (20, 2 * d, d)
    np.testing.assert_allclose(chains[True][0], chains[False][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(chains[True][1], chains[False][1], rtol=1e-6)


def test_a_refused_density_is_sampled_on_roadrunner_and_counted(gaussian):
    """A run without a PEtab v1 export (or whose problem the core refuses) keeps today's target."""
    from phoskintime.networkmodel.sim import core_runtime

    with pytest.raises(pz.CoreRefused, match="no PEtab v1 export"):
        pz._core_target(str(gaussian))
    core_runtime.reset()
    pz._CACHE[str(gaussian.resolve())].sys.backend = "core"
    (gaussian / "posterior").mkdir()
    (gaussian / "posterior" / "posterior.json").write_text(json.dumps(
        {"pids": [], "values": [], "covariance": []}))
    (gaussian / "optimization").mkdir()
    (gaussian / "optimization" / "multistart_summary.csv").write_text("selected_best,final_objective\nTrue,0.0\n")
    pz._CACHE[str(gaussian.resolve())].idx = SimpleNamespace(proteins=["G"], kinases=["K"], sites=[[]])
    from phoskintime.networkmodel.run.sections import MCMC

    settings = {k: v.default for k, v in MCMC.items()}
    settings.update(scope="network", chains=1, min_steps=10, max_steps=10, checkpoint_every=10, walkers_per_dim=2)
    pz.run_mcmc(gaussian, settings)
    record = core_runtime.record()["mcmc"]
    assert (record["core"], record["sbmlsim"]) == (0, 1) and "PEtab" in record["fallback_reasons"][0]
    diagnostics = json.loads((gaussian / "mcmc" / "network" / "diagnostics.json").read_text())
    assert diagnostics["engine"] == "sbmlsim"


@e2e
def test_the_runner_samples_on_the_core(tmp_path):
    """``--backend core`` with the default estimated noise: the fit falls back, the MCMC density is the core's."""
    pytest.importorskip("phoskintime_core")
    from tests.synthetic_network import ROOT, run_networkmodel

    out, conf, rc = run_networkmodel(
        tmp_path, flags=["--seed", "3", "--observation-model", "log_fc_gaussian", "--prior-file",
                         str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "mcmc",
                         "--backend", "core"],
        settings={"n_starts": 2, "laplace_draws": 100, **SMALL})
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["backend"]["mcmc"] == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    assert json.loads((out / "mcmc" / "A" / "diagnostics.json").read_text())["engine"] == "core"

    # MPI: each process evaluates single points of the core's density (skipped without mpiexec)
    if shutil.which("mpiexec") is None:
        return
    copy = tmp_path / "copy"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("mcmc"))
    done = subprocess.run(["mpiexec", "--oversubscribe", "-n", "4", sys.executable, "-m",
                           "phoskintime.networkmodel.uncertainty.posterior_zeus", "--run", str(copy), "--conf",
                           str(conf)], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)})
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads((copy / "mcmc" / "A" / "diagnostics.json").read_text())["engine"] == "core"
