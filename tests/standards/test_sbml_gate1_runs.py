"""Gate 1 on real (synthetic) runs: the SBML model of every model family and of every option that changes the model is
the model the fit uses (owner decision PHASE_FINAL_ADD4). Each case makes a short synthetic run (tests/synthetic_network)
and checks it in a fresh process (tests/standards/gate1_case.py): validation, the right-hand side at 300 random states,
trajectories at the data time points, a dense grid and every PCHIP knot, and the fit's fold-change observables, in
roadrunner and sbmlsim against independent references (the plan's own right-hand side; scipy Radau on it).

Runs the runner (minutes per case), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

ROOT = Path(__file__).resolve().parents[2]
CODES = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}

# case -> (model, settings (keys of config.toml), runner flags)
CASES = {
    "distributive": ("distributive", {}, []),
    "sequential": ("sequential", {}, []),
    "combinatorial": ("combinatorial", {}, []),
    "saturation": ("saturation", {}, []),
    "orphans_state": ("distributive", {}, ["--tf-orphan-policy", "state"]),
    "orphans_data_drive": ("distributive", {}, ["--tf-orphan-policy", "data_drive"]),
    "drive_baseline": ("distributive", {"drive_extrapolation": '"baseline"'}, []),
    "steady_state_start": ("distributive", {}, ["--initial-condition-policy", "steady_state_all"]),
    "weight_smoothing": ("distributive", {}, ["--weight-smoothing-kin", "0.3", "--weight-smoothing-tf", "0.2"]),
    "weight_smoothing_estimate": ("distributive", {}, ["--weight-smoothing-estimate", "true",
                                                       "--weight-smoothing-kin", "0.3", "--weight-smoothing-tf", "0.2"]),
}

TOL = {"rhs": 1e-12, "traj": 1e-8, "obs": 1e-8}  # traj/obs: relative to each species' / observable's own scale


@pytest.mark.parametrize("case", list(CASES))
def test_gate1_on_a_synthetic_run(tmp_path, case):
    model, settings, flags = CASES[case]
    out, conf, rc = run_networkmodel(tmp_path, model=model, max_iter=5, settings=settings or None, flags=flags)
    assert rc == 0
    result = tmp_path / "gate1.json"
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "standards" / "gate1_case.py"), str(out),
                           str(CODES[model]), str(result)], capture_output=True, text=True, timeout=3000,
                          env={**os.environ, "PYTHONPATH": str(ROOT),
                               # the rebuild reads the run's own configuration (import-time config, D2 P3)
                               "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)})
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(result.read_text())
    assert r["errors"] == 0 and r["other_warnings"] == [], r
    assert r["rhs_max_rel_flux_scale"] <= TOL["rhs"], r["rhs_max_rel_flux_scale"]
    if "rest_point_rel_scale" in r:  # steady_state_all: roadrunner's rest point is the plan's
        assert r["rest_point_rel_scale"] <= 1e-8 and r["rest_point_plan_residual"] <= 1e-8, r
    for key, value in r.items():
        if key.startswith("traj_"):
            assert value["max_rel_scale"] <= TOL["traj"], (key, value)
        if key.startswith("obs_"):
            for mod, v in value.items():
                assert v["max_rel_scale"] <= TOL["obs"], (key, mod, v)
