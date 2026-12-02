"""Bit identity of the fitted numbers under the legacy defaults (observation_model linear_fc_mse, the default
priors_lognormal.toml penalty prior, lbfgsb, tf_orphan_policy proxy, multistart threads, softplus parameterisation).

The golden files in ``tests/fixtures/golden_problem/<case>/`` were recorded on the synthetic example network
(networkmodel.example, no real data) at commit 5ae4d13, before the Problem module (networkmodel/problem.py) replaced
the runner's inline objective assembly and posterior_payload. Each case reruns the runner and requires every start's θ,
objective and iteration count, the picked objectives and (profile case) the reference refit and profile points to be
equal bit for bit (np.array_equal).

Runs the runner in its own process (minutes per case), so it runs only with PHOSKINTIME_E2E=1.
Record (only on the base commit): PHOSKINTIME_E2E=1 PHOSKINTIME_GOLDEN_RECORD=1 pytest tests/test_golden_problem.py
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

GOLDEN = Path(__file__).parent / "fixtures" / "golden_problem"
RECORD = os.environ.get("PHOSKINTIME_GOLDEN_RECORD") == "1"

# case -> (model, flags, cores, profile)
CASES = {
    "distributive": ("distributive", [], 2, False),
    "sequential": ("sequential", [], 2, False),
    "combinatorial": ("combinatorial", [], 2, False),
    "saturation": ("saturation", [], 2, False),
    "distributive_processes": ("distributive", ["--multistart-parallel", "processes"], 2, False),
    "distributive_profile": ("distributive", [], 2, True),
}

SUMMARY_COLUMNS = ["start_id", "seed", "final_objective", "number_of_iterations", "convergence_status", "success",
                   "selected_best", "kkt_residual"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def _collect(out: Path) -> dict[str, pd.DataFrame | dict]:
    """The numbers compared bit for bit: every start's θ and its summary, and the picked objectives."""
    opt = out / "optimization"
    got: dict[str, pd.DataFrame | dict] = {
        "multistart_summary.csv": _read_csv(opt / "multistart_summary.csv")[SUMMARY_COLUMNS],
        "multistart_parameters.csv": _read_csv(opt / "multistart_parameters.csv"),
        "picked_objectives.json": json.loads((out / "picked_objectives.json").read_text()),
    }
    prof = out / "profiles"
    if (prof / "profile_reference.json").is_file():
        ref = json.loads((prof / "profile_reference.json").read_text())
        got["profile_reference.json"] = {k: v for k, v in ref.items()
                                         if isinstance(v, (int, float, list)) and not isinstance(v, bool)}
        for f in sorted(prof.glob("profile_likelihood_*.csv")):
            if "round" in f.name:
                continue
            df = _read_csv(f)
            got[f.name] = df[[c for c in df.columns if "time" not in c and "seconds" not in c]]
    return got


def _equal(a, b) -> bool:
    if isinstance(a, pd.DataFrame):
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            return False
        for c in a.columns:
            x, y = a[c].to_numpy(), b[c].to_numpy()
            if x.dtype.kind == "f" or y.dtype.kind == "f":
                if not np.array_equal(x.astype(float), y.astype(float), equal_nan=True):
                    return False
            elif not np.array_equal(x.astype(str), y.astype(str)):
                return False
        return True
    if isinstance(a, dict):
        if set(a) != set(b):
            return False
        return all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return False
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a + b):
            return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)
        return all(_equal(x, y) for x, y in zip(a, b))  # e.g. the reference's per-start records
    if isinstance(a, float) or isinstance(b, float):
        return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)
    return a == b


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden_fit_is_bit_identical(tmp_path, case):
    model, flags, cores, profile = CASES[case]
    out, _conf, rc = run_networkmodel(tmp_path / case, flags=flags, model=model, optimizer=None, cores=cores,
                                      profile=profile, profile_grid_size=3)
    assert rc == 0, (tmp_path / case / "run.log").read_text()[-4000:]
    got = _collect(out)
    dest = GOLDEN / case
    if RECORD:
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for name, value in got.items():
            if isinstance(value, pd.DataFrame):
                value.to_csv(dest / name, index=False)
            else:
                (dest / name).write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
        return
    assert dest.is_dir(), f"no golden files for {case}"
    expected_names = sorted(p.name for p in dest.iterdir())
    assert sorted(got) == expected_names
    for name in expected_names:
        want = _read_csv(dest / name) if name.endswith(".csv") else json.loads((dest / name).read_text())
        assert _equal(got[name], want), f"{case}/{name} differs from the golden record"
