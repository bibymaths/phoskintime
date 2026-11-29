"""DECISIONS_S4 item 2: a restarted profile run skips the finished parameters and gives the same results.

Infrastructure only; the profile mathematics is unchanged. The workers are faked here (the real kill/restart check on
synthetic data is in .mx/reports/PROFILE_CHECKPOINT.md)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import networkmodel.BayesianInference as bi


class Killed(BaseException):
    """Stands for the interruption of the orchestrating process."""


def _fake(root, launched, *, kill_at=None, fail=(), beat_rounds=()):
    """Fake workers. The reference worker returns f_ref = 1.0 (0.9 for a refit from --starts-file); a parameter worker
    writes one point at f_ref + 0.01 (parameter 0 also one at f_ref - 0.05 in the rounds ``beat_rounds``).
    Launching parameter ``kill_at`` raises Killed; parameters in ``fail`` fail."""

    class P:
        def __init__(self, cmd, stdout=None, stderr=None, cwd=None, env=None):
            self.idx = int(cmd[cmd.index("--parameter-index") + 1]) if "--parameter-index" in cmd else -1
            self.cmd, self.returncode, self.pid = cmd, None, 1
            if kill_at is not None and self.idx == kill_at:
                raise Killed
            launched.append(self.idx)

        def poll(self):
            if self.returncode is not None:
                return self.returncode
            ref_path = root / "profiles" / "profile_reference.json"
            self.returncode = 0
            if self.idx < 0:
                f = 0.9 if "--starts-file" in self.cmd else 1.0
                ref_path.write_text(json.dumps({"f_ref": f, "theta_ref": [0.0, 0.0], "status": "converged",
                                                "threshold": 0.1}))
                return 0
            f_ref = json.loads(ref_path.read_text())["f_ref"]
            d = root / "profile_workers" / f"param_{self.idx:04d}"
            d.mkdir(parents=True, exist_ok=True)
            if self.idx in fail:
                self.returncode = 1
                (d / "profile_status.json").write_text(json.dumps(
                    {"parameter_index": self.idx, "success": False, "state": "failed", "result_csv": ""}))
                return 1
            rows = [{"parameter_name": f"param_{self.idx}", "parameter_index": self.idx, "side": "above",
                     "grid_value_physical": 2.0, "objective_value": f_ref + 0.01 * (self.idx + 1), "success": True,
                     "convergence_status": "converged", "optimized_free_parameters": json.dumps([1.0, 1.0])}]
            if self.idx == 0 and f_ref == 1.0 and 0 in beat_rounds:
                rows.append({**rows[0], "objective_value": f_ref - 0.05,
                             "optimized_free_parameters": json.dumps([7.0, 0.0])})
            csv = d / f"profile_likelihood_param_{self.idx}.csv"
            pd.DataFrame(rows).to_csv(csv, index=False)
            (d / "profile_status.json").write_text(json.dumps(
                {"parameter_index": self.idx, "success": True, "state": "complete", "result_csv": str(csv)}))
            return 0

    return P


def _setup(root):
    rc = root / "posterior_payload" / "posterior_run_config.json"
    rc.parent.mkdir(parents=True)
    rc.write_text("{}")
    np.save(rc.parent / "posterior_theta0.npy", np.array([0.0, 0.0]))
    return rc


def _run(root, monkeypatch, launched, *, indices=(0, 1, 2), grid_size=2, **fake):
    monkeypatch.setattr(bi.subprocess, "Popen", _fake(root, launched, **fake))
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    return bi.run_profile_likelihood_standalone_processes(
        run_config_path=root / "posterior_payload" / "posterior_run_config.json", output_dir=root,
        parameter_indices=list(indices), grid_size=grid_size, max_workers=1)


def _interrupted(root, monkeypatch, **fake):
    _setup(root)
    launched = []
    with pytest.raises(Killed):
        _run(root, monkeypatch, launched, **fake)
    return launched


@pytest.mark.xfail(strict=True, reason="DECISIONS_S4 2: no per-parameter checkpoint yet")
def test_restart_skips_finished_parameters_and_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    full = tmp_path / "full"
    _setup(full)
    ref_out = _run(full, monkeypatch, [])

    part = tmp_path / "part"
    assert _interrupted(part, monkeypatch, kill_at=2) == [-1, 0, 1]
    launched = []
    out = _run(part, monkeypatch, launched)

    assert launched == [2]  # reference and parameters 0, 1 are taken from the checkpoints
    for name in ("profile_likelihood_summary.csv", "profile_reference.json", "profile_likelihood_param_1.csv"):
        assert (part / "profiles" / name).read_text() == (full / "profiles" / name).read_text()
    pd.testing.assert_frame_equal(out["summary"], ref_out["summary"])
    assert out["reference"] == ref_out["reference"] and out["refinement"] == ref_out["refinement"]
    assert list(out["worker_status"]["parameter_index"]) == [0, 1, 2]


@pytest.mark.xfail(strict=True, reason="DECISIONS_S4 2: no per-parameter checkpoint yet")
def test_checkpoint_is_not_reused_for_a_different_grid_or_a_different_fit(tmp_path, monkeypatch):
    _setup(tmp_path)
    _run(tmp_path, monkeypatch, [])
    again = []
    _run(tmp_path, monkeypatch, again)
    assert again == []  # nothing changed: everything is reused

    grid = []
    _run(tmp_path, monkeypatch, grid, grid_size=4)
    assert grid == [0, 1, 2]  # the reference does not depend on the grid size

    np.save(tmp_path / "posterior_payload" / "posterior_theta0.npy", np.array([0.0, 1.0]))
    fit = []
    _run(tmp_path, monkeypatch, fit)
    assert fit == [-1, 0, 1, 2]


def test_failed_parameters_are_run_again(tmp_path, monkeypatch):
    _setup(tmp_path)
    _run(tmp_path, monkeypatch, [], fail={1})
    launched = []
    out = _run(tmp_path, monkeypatch, launched)
    assert 1 in launched
    assert sorted(out["summary"]["parameter_index"].unique()) == [0, 1, 2]


@pytest.mark.xfail(strict=True, reason="DECISIONS_S4 2: no per-parameter checkpoint yet")
def test_restart_in_a_refinement_round_reuses_both_rounds(tmp_path, monkeypatch):
    full = tmp_path / "full"
    _setup(full)
    ref_out = _run(full, monkeypatch, [], beat_rounds={0})
    assert ref_out["refinement"]["rounds"] == 1

    part = tmp_path / "part"
    _setup(part)
    # interrupt in round 1: parameter 2 is killed at its second launch
    calls, launched = {"n": 0}, []
    base = _fake(part, launched, beat_rounds={0})

    class P(base):
        def __init__(self, cmd, **kw):
            if "--parameter-index" in cmd and cmd[cmd.index("--parameter-index") + 1] == "2":
                calls["n"] += 1
                if calls["n"] == 2:
                    raise Killed
            super().__init__(cmd, **kw)

    monkeypatch.setattr(bi.subprocess, "Popen", P)
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    with pytest.raises(Killed):
        bi.run_profile_likelihood_standalone_processes(
            run_config_path=part / "posterior_payload" / "posterior_run_config.json", output_dir=part,
            parameter_indices=[0, 1, 2], grid_size=2, max_workers=1)
    assert launched == [-1, 0, 1, 2, -1, 0, 1]

    resumed = []
    out = _run(part, monkeypatch, resumed, beat_rounds={0})
    assert resumed == [2]
    pd.testing.assert_frame_equal(out["summary"], ref_out["summary"])
    assert out["refinement"] == ref_out["refinement"]
