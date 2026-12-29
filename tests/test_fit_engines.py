"""The fit engines (phoskintime.networkmodel.fit.ENGINES): each fit_engine choice has its module, and the scipy engine
(#109) takes the sbmlsim engine's refusals plus algorithms other than least squares."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from phoskintime.networkmodel import fit
from phoskintime.networkmodel.run.options import OPTIONS


def test_every_engine_choice_has_a_module_with_its_entry_points():
    choices = next(o for o in OPTIONS if o.key == "fit_engine").choices
    assert set(choices) == set(fit.ENGINES)
    for name in ("sbmlsim", "scipy", "core"):  # pypesto needs the amici environment
        module = fit.engine(name)
        assert callable(module.fit) and callable(module.unsupported) and module.RUNS_DIR.startswith("optimization/")
    assert len({fit.engine(n).RUNS_DIR for n in ("sbmlsim", "scipy", "core")}) == 3
    with pytest.raises(KeyError):
        fit.engine("jax")


@pytest.mark.parametrize("algorithm, refused", [("least_square", False), ("differential_evolution", True)])
def test_the_scipy_engine_fits_least_squares_only(monkeypatch, algorithm, refused):
    from phoskintime.networkmodel.fit import fit_scipy, fit_sbmlsim

    monkeypatch.setattr(fit_sbmlsim, "unsupported", lambda problem_def, eff: [])
    why = fit_scipy.unsupported(SimpleNamespace(), {"options": {"fit_algorithm": algorithm}})
    assert bool(why) is refused and (not refused or "least_square" in why[0])


@pytest.mark.parametrize("options, prior, words", [
    ({}, None, None),
    ({"fit_algorithm": "differential_evolution"}, None, "differential_evolution"),
    ({"fit_loss": "soft_l1"}, None, "fit_loss"),
    ({}, SimpleNamespace(n_hyper=1, laplacian=None), "correlated priors"),
    ({}, SimpleNamespace(n_hyper=0, laplacian={"edges": 1}), "correlated priors"),
], ids=["fits", "differential evolution", "loss", "pooled fixed_tau", "network Laplacian"])
def test_the_core_engines_refusals(monkeypatch, options, prior, words):
    from phoskintime.networkmodel.fit import fit_core, fit_sbmlsim

    monkeypatch.setattr(fit_sbmlsim, "unsupported", lambda problem_def, eff: [])
    monkeypatch.setattr(fit_core, "find_spec", lambda name: object())
    why = fit_core.unsupported(SimpleNamespace(prior=prior), {"options": options})
    assert (why == []) if words is None else (len(why) == 1 and words in why[0]), why
    monkeypatch.setattr(fit_core, "find_spec", lambda name: None)
    assert any("not installed" in w for w in fit_core.unsupported(SimpleNamespace(prior=None), {"options": {}}))


@pytest.mark.parametrize("engine, backend, refusals, expected", [
    ("sbmlsim", "sbmlsim", [], "sbmlsim"), ("sbmlsim", "core", [], "core"), ("sbmlsim", "core", ["no"], "sbmlsim"),
    ("scipy", "core", [], "scipy"), ("core", "sbmlsim", [], "core")])
def test_which_engine_the_runner_takes(monkeypatch, engine, backend, refusals, expected):
    from phoskintime.networkmodel.fit import fit_core
    from phoskintime.networkmodel.run import runner
    from phoskintime.networkmodel.sim import core_runtime

    monkeypatch.setattr(fit_core, "unsupported", lambda problem_def, eff: refusals)
    core_runtime.reset()
    args = SimpleNamespace(fit_engine=engine, backend=backend, n_starts=3)
    assert runner._fit_engine(None, args, {}) == expected
    assert core_runtime.record()["fit"]["sbmlsim"] == (3 if refusals else 0)
    core_runtime.reset()
