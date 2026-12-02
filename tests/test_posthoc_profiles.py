"""P6: post-hoc profiles (``phoskintime analyze profiles``) write under <out>/<run name>/, never into the run's own
profiles/, profile_workers/, plots/ or profile_checkpoints/; the in-run profiles keep their layout.
The workers are faked (as in test_profile_checkpoint.py)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

import networkmodel.BayesianInference as bi


def _fake(launched):
    class P:
        def __init__(self, cmd, stdout=None, stderr=None, cwd=None, env=None):
            self.cmd, self.returncode, self.pid = cmd, None, 1
            self.idx = int(cmd[cmd.index("--parameter-index") + 1]) if "--parameter-index" in cmd else -1
            self.root = __import__("pathlib").Path(
                cmd[cmd.index("--out-dir") + 1] if "--out-dir" in cmd else cmd[cmd.index("--run-dir") + 1])
            launched.append(cmd)

        def poll(self):
            self.returncode = 0
            ref = self.root / "profiles" / "profile_reference.json"
            if self.idx < 0:
                ref.parent.mkdir(parents=True, exist_ok=True)
                ref.write_text(json.dumps({"f_ref": 1.0, "theta_ref": [0.0], "status": "converged",
                                           "threshold": 0.1}))
                return 0
            d = self.root / "profile_workers" / f"param_{self.idx:04d}"
            d.mkdir(parents=True, exist_ok=True)
            csv = d / f"profile_likelihood_param_{self.idx}.csv"
            pd.DataFrame([{"parameter_name": f"param_{self.idx}", "parameter_index": self.idx, "side": "above",
                           "grid_value_physical": 2.0, "objective_value": 1.01, "success": True,
                           "convergence_status": "converged",
                           "optimized_free_parameters": json.dumps([1.0])}]).to_csv(csv, index=False)
            (d / "profile_status.json").write_text(json.dumps(
                {"parameter_index": self.idx, "success": True, "state": "complete", "result_csv": str(csv)}))
            return 0
    return P


def _run_folder(root):
    (root / "model_spec").mkdir(parents=True)
    (root / "model_spec" / "spec.json").write_text("{}")
    np.save(root / "model_spec" / "theta_hat.npy", np.array([0.0]))
    (root / "profiles").mkdir()
    (root / "profiles" / "profile_reference.json").write_text('{"f_ref": 5.0}')  # the in-run profiles
    (root / "parameter_status.csv").write_text("parameter\n")
    return root


def _snapshot(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_post_hoc_profiles_write_only_to_the_output_folder(tmp_path, monkeypatch):
    run = _run_folder(tmp_path / "run")
    before = _snapshot(run)
    launched = []
    monkeypatch.setattr(bi.subprocess, "Popen", _fake(launched))
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    out = run / "analysis" / "profiles" / "run"
    res = bi.run_profile_likelihood_standalone_processes(run_dir=run, out_dir=out, parameter_indices=[0],
                                                         grid_size=2)
    assert all("--out-dir" in c and c[c.index("--run-dir") + 1] == str(run) for c in launched)
    after = _snapshot(run)
    assert {k: v for k, v in after.items() if k in before} == before
    assert all(k.parts[:2] == ("analysis", "profiles") for k in set(after) - set(before))
    assert (out / "profiles" / "profile_likelihood_summary.csv").is_file()
    assert (out / "profiles" / "profile_reference.json").is_file()
    assert res["output_dir"] == out / "profiles" and res["reference"]["f_ref"] == 1.0


def test_in_run_profiles_keep_their_layout(tmp_path, monkeypatch):
    run = _run_folder(tmp_path / "run")
    launched = []
    monkeypatch.setattr(bi.subprocess, "Popen", _fake(launched))
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    bi.run_profile_likelihood_standalone_processes(run_dir=run, parameter_indices=[0], grid_size=2)
    assert not any("--out-dir" in c for c in launched)  # the worker command of an in-run profile is unchanged
    assert (run / "profiles" / "profile_likelihood_summary.csv").is_file()
    assert (run / "profile_checkpoints").is_dir()


def test_profile_worker_output_folder_defaults_to_the_run(tmp_path):
    from networkmodel.ProfileWorker import reference_path

    assert reference_path(tmp_path) == tmp_path / "profiles" / "profile_reference.json"
