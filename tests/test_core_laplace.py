"""``backend = "core"`` of the Laplace posterior and of the empirical-Bayes variance step
(``uncertainty.posterior_sbmlsim.laplace_at``): phoskintime-core's Fisher information and Laplace approximation give
sbmlsim's, on an invented problem (covariance 1e-4 relative, ACCEPTANCE; same parameters and problem list). The runner
runs (empirical Bayes and the posterior of a finished run) are end to end only: PHOSKINTIME_E2E=1. An estimated noise
(the default under log_fc_gaussian) is refused by the core's problem surface and computed by sbmlsim.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.test_profile_walk import _decay_problem


def _with_priors(folder, upper_kd: float):
    """The decay problem of the walk test with normal priors on log10 and ``kd`` bounded above by ``upper_kd``."""
    from phoskintime.networkmodel.exchange.petab import convert

    _decay_problem(folder)
    table = pd.read_csv(folder / "v1" / "parameters.tsv", sep="\t")
    table = table.astype({"upperBound": float, "nominalValue": float})
    table.loc[table["parameterId"] == "kd", "upperBound"] = upper_kd
    table.loc[table["parameterId"] == "kd", "nominalValue"] = min(1.0, upper_kd)
    table["objectivePriorType"] = "parameterScaleNormal"
    table["objectivePriorParameters"] = "0;1"
    table.to_csv(folder / "v1" / "parameters.tsv", sep="\t", index=False)
    return convert(folder / "v1", folder / "v2_priors")


@pytest.mark.parametrize("upper_kd", [100.0, 0.5])  # 0.5: the fit's kd ends at its bound, a reported problem
def test_the_cores_laplace_posterior_is_sbmlsims(tmp_path, upper_kd):
    pytest.importorskip("phoskintime_core")
    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.sim import core_runtime
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import laplace_at

    yaml_file = _with_priors(tmp_path, upper_kd)
    table = pd.read_csv(tmp_path / "v1" / "parameters.tsv", sep="\t").set_index("parameterId")
    changes = {"objective": ObjectiveType.POSTERIOR, "relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}
    values = {"ks": 2.0, "kd": 0.5}
    core_runtime.reset()
    got = {core: laplace_at(yaml_file, tmp_path / "v1", values, "run_0", changes, table, 1, core=core)
           for core in (False, True)}
    (a, tol_a, _, data_a, engine_a), (b, tol_b, _, data_b, engine_b) = got[False], got[True]
    assert (engine_a, engine_b) == ("sbmlsim", "core")
    assert core_runtime.record()["laplace"] == {"core": 1, "sbmlsim": 0, "fallback_reasons": []}
    assert list(b.pids) == list(a.pids) and b.k == a.k
    assert list(b.problems) == list(a.problems) and bool(a.problems) == (upper_kd == 0.5)
    np.testing.assert_allclose(b.mean, a.mean, rtol=1e-12)
    np.testing.assert_allclose(b.covariance, a.covariance, rtol=1e-4)
    assert data_b == pytest.approx(data_a, rel=1e-4) and tol_b == pytest.approx(tol_a, rel=1e-4)
    documents = []
    for name, post in (("a", a), ("b", b)):
        post.write(tmp_path / f"{name}.json")
        documents.append(json.loads((tmp_path / f"{name}.json").read_text()))
    assert set(documents[1]) == set(documents[0])


def test_a_refused_problem_is_computed_by_sbmlsim(tmp_path, monkeypatch):
    pytest.importorskip("phoskintime_core")
    from phoskintime_core._core import UnsupportedError
    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.sim import core_runtime
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import laplace_at

    yaml_file = _with_priors(tmp_path, 100.0)
    table = pd.read_csv(tmp_path / "v1" / "parameters.tsv", sep="\t").set_index("parameterId")

    def refuse(*a, **k):
        raise UnsupportedError("unsupported: invented")

    monkeypatch.setattr(core_runtime, "fit_problem", refuse)
    core_runtime.reset()
    out = laplace_at(yaml_file, tmp_path / "v1", {"ks": 2.0, "kd": 0.5}, "run_0",
                     {"objective": ObjectiveType.POSTERIOR}, table, 1, core=True)
    assert out[4] == "sbmlsim"
    record = core_runtime.record()["laplace"]
    assert (record["core"], record["sbmlsim"]) == (0, 1) and "invented" in record["fallback_reasons"][0]


def test_a_construct_the_petab_reader_refuses_is_computed_by_sbmlsim(tmp_path, monkeypatch):
    """``petab_import.Unsupported`` (a ValueError, not the engine's ``UnsupportedError``) of the fit and Laplace
    paths: each falls back and is counted."""
    pytest.importorskip("phoskintime_core")
    from types import SimpleNamespace

    from phoskintime_core import backend as cb
    from phoskintime_core.petab_import import Unsupported
    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.fit import fit_core, fit_sbmlsim
    from phoskintime.networkmodel.sim import core_runtime
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import laplace_at

    yaml_file = _with_priors(tmp_path, 100.0)
    table = pd.read_csv(tmp_path / "v1" / "parameters.tsv", sep="\t").set_index("parameterId")

    def refuse(*a, **k):
        raise Unsupported("invented PEtab construct")

    monkeypatch.setattr(cb, "load_petab", refuse)
    core_runtime.reset()
    out = laplace_at(yaml_file, tmp_path / "v1", {"ks": 2.0, "kd": 0.5}, "run_0",
                     {"objective": ObjectiveType.POSTERIOR}, table, 1, core=True)
    assert out[4] == "sbmlsim"
    assert core_runtime.backend_problem(tmp_path / "v1", None, "empirical_bayes", records=True) is None
    assert core_runtime.fit_backend(tmp_path / "v1", None, 3, area="profile") == "sbmlsim"
    record = core_runtime.record()
    assert [(record[a]["core"], record[a]["sbmlsim"]) for a in ("laplace", "empirical_bayes", "profile")] == \
        [(0, 1), (0, 1), (0, 3)]
    assert all("invented PEtab construct" in record[a]["fallback_reasons"][0]
               for a in ("laplace", "empirical_bayes", "profile"))
    # the core fit engine refuses the run before any start; the runner then counts it and takes sbmlsim
    monkeypatch.setattr(fit_sbmlsim, "write_problem", lambda *a, **k: (yaml_file, None))
    with pytest.raises(fit_core.CoreRefused, match="invented PEtab construct"):
        fit_core.fit(SimpleNamespace(prior=None), None, output_dir=tmp_path, eff={}, n_starts=1, seed=0, cores=1,
                     rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
@pytest.mark.parametrize("mode", ["penalty", "likelihood"])
def test_a_run_with_empirical_bayes_takes_the_core_backend(tmp_path, monkeypatch, mode):
    """The runner under ``--backend core``: the empirical-Bayes loop; and in likelihood mode the Laplace posterior of
    that run under both backends."""
    pytest.importorskip("phoskintime_core")
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import run_posterior
    from tests.synthetic_network import run_networkmodel
    from tests.test_empirical_bayes_sbmlsim import _pooled_priors

    source = "priors_lognormal.toml" if mode == "penalty" else "priors_likelihood.toml"
    flags = ["--seed", "3", "--prior-file", str(_pooled_priors(tmp_path, source)), "--backend", "core"]
    settings = {"n_starts": 2}
    if mode == "likelihood":
        flags += ["--observation-model", "log_fc_gaussian"]
        settings["fit_tolerance"] = 1e-8
        settings["noise_sigma"] = '"fixed"'  # the core's problem surface refuses an estimated noise (fallback)
    out, conf, rc = run_networkmodel(tmp_path / "run", cores=4, settings=settings, flags=flags)
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    print("BACKEND", json.dumps(meta["backend"], indent=1))
    pooling = meta["pooling"]
    pool = next(iter(pooling["pools"].values()))
    print("POOL", pooling["engine"], pooling["status"], pooling["iterations"], pool["mu"], pool["tau"])
    record = meta["backend"]["empirical_bayes"]
    assert record["core"] == pooling["iterations"] + 1 and record["sbmlsim"] == 0
    assert pooling["engine"] == "core"
    if mode == "penalty":
        return
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(conf))
    res = {}
    for backend in ("core", "sbmlsim"):
        text = (out / "metadata.json").read_text()
        data = json.loads(text)
        data["effective_settings"]["options"]["backend"] = backend
        (out / "metadata.json").write_text(json.dumps(data))
        res[backend] = run_posterior(out, tmp_path / backend, draws=10, seed=0)
    a, b = res["sbmlsim"], res["core"]
    assert (a["diagnostics"]["engine"], b["diagnostics"]["engine"]) == ("sbmlsim", "core")
    assert b["posterior"].pids == list(a["posterior"].pids)
    assert b["diagnostics"]["problems"] == a["diagnostics"]["problems"]
    scale = np.sqrt(np.diag(np.asarray(a["posterior"].covariance)))
    diff = np.abs(np.asarray(b["posterior"].covariance) - np.asarray(a["posterior"].covariance))
    print("COV", float((diff / np.outer(scale, scale)).max()))
    assert (diff <= 1e-4 * np.outer(scale, scale)).all()
