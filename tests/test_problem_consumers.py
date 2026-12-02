"""D1/D2 P2, P7: every rebuild goes through networkmodel.problem (model_spec/); posterior_payload, PosteriorWorker and
the NumPyro pseudo-likelihood posterior are removed; LK-2 (networkmodel.bayes_run) is the only posterior."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", ["networkmodel.ProfileWorker", "networkmodel.multistart_workers",
                                    "networkmodel.bayes_run", "networkmodel.analysis.design_report",
                                    "networkmodel.exchange.petab"])
def test_every_rebuild_uses_load_problem(module):
    src = inspect.getsource(importlib.import_module(module))
    assert "load_problem(" in src
    assert "build_networkmodel_posterior_context" not in src and "posterior_payload" not in src


def test_the_runner_builds_through_the_problem_and_writes_the_specification_once():
    from networkmodel import runner

    src = inspect.getsource(runner.main)
    assert "build_problem(" in src and "fit_prior(" in src and "write_model_spec(" in src and "write_fit(" in src
    assert "GlobalODEScalarObjective(" not in inspect.getsource(runner)  # the one constructor: Problem.make_objective
    assert "write_posterior_payload" not in inspect.getsource(runner)
    from networkmodel import problem

    assert inspect.getsource(problem).count("GlobalODEScalarObjective(") == 1


def test_posterior_payload_and_the_pseudo_likelihood_posterior_are_removed():
    import networkmodel.BayesianInference as bi
    import networkmodel.PosteriorObjective as po

    for name in ("write_posterior_payload", "build_networkmodel_posterior_context", "run_directories"):
        assert not hasattr(po, name), name
    for name in ("run_numpyro_posterior", "run_numpyro_posterior_standalone_processes", "_theta_to_unit_interval",
                 "configure_numpyro_parallel_chains"):
        assert not hasattr(bi, name), name
    assert not (ROOT / "networkmodel" / "PosteriorWorker.py").exists()
    for name in ("build_run_system", "load_run_system", "live_settings"):  # kept
        assert hasattr(po, name), name


def test_only_the_refusal_message_names_posterior_payload():
    hits = [p.relative_to(ROOT).as_posix() for p in (ROOT / "networkmodel").rglob("*.py")
            if "posterior_payload" in p.read_text(encoding="utf-8")]
    assert hits == ["networkmodel/problem.py"]
