"""Findings of the S5 read-only review of the non-default options (and one script whose behaviour they changed)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

KIN = pd.DataFrame({"protein": ["ABL2"], "psite": ["Y_439"], "kinase": ["ABL2"], "alpha": [1.0]})
TF = pd.DataFrame({"tf": ["TP53"], "target": ["ABL2"], "alpha": [1.0]})
PHO = pd.DataFrame({"protein": ["TP53", "TP53", "ABL2"], "psite": ["S_15", "S_20", "Y_439"], "time": [4.0, 4.0, 4.0],
                    "fc": [2.0, 4.0, 1.5]})
NONE = pd.DataFrame(columns=["protein", "time", "fc"])


def test_phospho_drive_uses_the_orphans_own_sites_which_the_kinase_net_filter_removes():
    from networkmodel.tf_orphans import prepare_regulators

    filtered = PHO[PHO["protein"] == "ABL2"]  # what the runner keeps for the loss
    _, tf, _, info = prepare_regulators(KIN, TF, NONE, filtered, NONE, policy="data_drive", measurement="phospho",
                                        drive_pho=PHO)
    assert info["driven"]["TP53"]["psites"] == ["S_15", "S_20"] and list(tf["tf"]) == ["TP53"]
    np.testing.assert_allclose(info["drive_values"]["TP53"], [3.0])


def test_driven_tf_observations_leave_the_loss_frames():
    from networkmodel.tf_orphans import drop_driven_observations

    out = drop_driven_observations({"driven": {"TP53": {}}}, PHO)[0]
    assert list(out["protein"]) == ["ABL2"]


def test_runner_and_rebuild_pass_the_unfiltered_phospho_data():
    import inspect

    from networkmodel import PosteriorObjective, runner

    # Final phase A1: the runner builds its network through PosteriorObjective.build_run_system (one data path).
    assert "drive_pho=df_pho_unfiltered" in inspect.getsource(PosteriorObjective.build_run_system)
    assert "build_run_system(args" in inspect.getsource(runner)


@pytest.mark.parametrize("settings, refused", [
    ({}, False),
    ({"tf_orphan_policy": "proxy", "weight_smoothing_kin": 0.0, "weight_smoothing_tf": 0.0}, False),
    ({"tf_orphan_policy": "data_drive"}, True),
    ({"weight_smoothing_tf": 0.1}, True),
    ({"initial_condition_policy": "steady_state_all"}, True),
])
def test_sbml_export_refuses_runs_it_cannot_rebuild(tmp_path, settings, refused):
    from scripts.export.export_model_to_sbml import check_run_exportable

    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": settings}))
    if refused:
        with pytest.raises(RuntimeError, match=next(iter(settings))):
            check_run_exportable(tmp_path)
    else:
        check_run_exportable(tmp_path)


def test_sbml_export_main_calls_the_check():
    import inspect

    from scripts.export import export_model_to_sbml as ex

    assert "check_run_exportable(results)" in inspect.getsource(ex.main)


def test_indefinite_members_are_left_out_of_mu_and_tau():
    from networkmodel.empirical_bayes import pool_update

    m, V = np.array([-1.0, 1.0, 5.0]), np.array([0.5, 0.5, np.nan])
    mu, tau, n = pool_update(m, V, indefinite=np.array([False, False, True]))
    assert (mu, tau, n) == pytest.approx(pool_update(m[:2], V[:2]))
    mu, tau, n = pool_update(m, np.full(3, np.nan), indefinite=np.ones(3, bool))
    assert mu is None and tau is None and n == 0


def test_outer_loop_keeps_mu_and_tau_when_every_member_is_indefinite():
    from networkmodel.empirical_bayes import run_empirical_bayes

    def inner(values, theta):
        return {"theta": theta, "objective": 1.0, "ln_members": {"g": np.array([7.0, 9.0])},
                "V": {"g": np.full(2, np.nan)}, "indefinite_mask": {"g": np.ones(2, bool)}}

    out = run_empirical_bayes({"g": (0.5, 1.0)}, inner, theta0=np.zeros(1), max_iter=2)
    assert out["values"]["g"] == (0.5, 1.0) and out["status"] == "empirical_bayes_not_converged"


def test_temporal_sensitivity_uses_the_shared_rebuild(monkeypatch):
    """DECISIONS_S6 3c: no redirection of its own any more; the fitted network comes from load_run_system (checked end
    to end in tests/test_s6_end_to_end.py)."""
    from types import SimpleNamespace

    import networkmodel.PosteriorObjective as po
    import scripts.analysis.temporal_sensitivity as ts

    assert not hasattr(ts, "redirect_orphan_tfs")
    seen = {}
    fake = SimpleNamespace(sys="SYS", idx=SimpleNamespace(proteins=["A"]), df_tf_model=pd.DataFrame({"tf": ["T"]}),
                           tf_info={"policy": "state"})
    monkeypatch.setattr(po, "load_run_system", lambda d: seen.setdefault("dir", d) and fake)
    assert ts.setup_gsa_system("RUN") == ("SYS", fake.idx, fake.df_tf_model) and seen["dir"] == "RUN"

