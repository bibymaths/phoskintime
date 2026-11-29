"""T1.1 review M1: readers of raw θ from a run folder use the run's own coordinate, never the current config."""
import json

import numpy as np
import pytest

pytestmark = pytest.mark.xfail(strict=True, reason="T1.1 review M1: set_mode_from_run / bundle loader not implemented yet")


@pytest.fixture(autouse=True)
def _reset():
    import networkmodel.parameterisation as P

    yield P
    P.set_mode("softplus")


@pytest.mark.parametrize("recorded, expect", [("log", "log"), ("softplus", "softplus"), (None, "softplus")])
def test_set_mode_from_run(tmp_path, _reset, recorded, expect):
    P = _reset
    eff = {} if recorded is None else {"parameterisation": recorded}
    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": eff}))
    P.set_mode("log" if expect == "softplus" else "softplus")  # the opposite of what the run says
    assert P.set_mode_from_run(tmp_path) == expect and P.get_mode() == expect


def test_dashboard_bundle_loader_sets_the_runs_mode(tmp_path, _reset):
    import pickle

    from networkmodel.dashboard_bundle import load_dashboard_bundle

    P = _reset
    (tmp_path / "artifacts").mkdir()
    with open(tmp_path / "artifacts" / "dashboard_bundle.pkl", "wb") as f:
        pickle.dump({"args": {"parameterisation": "log"}, "pareto_X": np.zeros((1, 2))}, f)
    P.set_mode("softplus")
    load_dashboard_bundle(tmp_path)
    assert P.get_mode() == "log"
    with open(tmp_path / "artifacts" / "dashboard_bundle.pkl", "wb") as f:
        pickle.dump({"args": {}, "pareto_X": np.zeros((1, 2))}, f)  # a pre-T1.1 bundle
    load_dashboard_bundle(tmp_path)
    assert P.get_mode() == "softplus"
