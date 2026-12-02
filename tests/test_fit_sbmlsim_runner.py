"""The runner's main fit in sbmlsim (fit_engine "sbmlsim", networkmodel.fit_sbmlsim; owner decision PHASE_FINAL_ADD4).

On the synthetic network (tests/synthetic_network):

- the run finishes; metadata.json["multistart"] records engine sbmlsim, every repeat, the kept one and the tolerances;
- optimization/multistart_summary.csv holds PhosKinTime's objective of every repeat, and sbmlsim's cost differs from
  it by one constant (the PEtab normalisation constant of the likelihood and the prior);
- θ̂ (model_spec/theta_hat.npy) is the kept repeat, and the rebuilt problem's objective at θ̂ is the recorded one (P2);
- a rerun into the same folder takes every repeat from optimization/sbmlsim_runs (resumable);
- a setting the PEtab problem cannot express stops the run with a message naming --fit-engine jax.

Runs the runner (minutes), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _run(tmp_path, n, flags=(), cores=4, rerun=False):
    return run_networkmodel(tmp_path, fit_engine="sbmlsim", optimizer=None, cores=cores, settings={"n_starts": n},
                            flags=["--seed", "3", *flags], rerun=rerun)


def test_the_runner_fits_with_sbmlsim_and_resumes(tmp_path):
    out, conf, rc = _run(tmp_path, 4)
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:] if (tmp_path / "run.log").exists() else rc
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "sbmlsim" and ms["status"] == "complete" and ms["requested"] == 4
    assert ms["completed"] >= 1 and len(ms["starts"]) == 4 and ms["resumed"] == 0
    assert ms["tolerances"]["relative"] > 0 and ms["versions"]["sbmlsim"]
    assert meta["effective_settings"]["fit_engine"] == "sbmlsim"

    s = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    ok = s[s["success"]]
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset
    best = ok.sort_values("final_objective").iloc[0]
    assert int(best["start_id"]) == ms["best_start_id"]

    theta_hat = np.load(out / "model_spec" / "theta_hat.npy")
    fit = json.loads((out / "model_spec" / "fit.json").read_text())
    assert np.isclose(fit["objective"], best["final_objective"], rtol=1e-8, atol=1e-10), (fit, best)
    pars = pd.read_csv(out / "optimization" / "best_fit.csv")
    names = [c for c in pars.columns if c not in ("start_id", "seed", "success", "selected_best")]
    assert np.allclose(pars[names].iloc[0].to_numpy(float), theta_hat, rtol=0, atol=0)

    # resumable: the same command into the same folder runs no repeat again
    out2, _, rc2 = _run(tmp_path, 4, rerun=True)
    assert rc2 == 0, (tmp_path / "run_rerun.log").read_text()[-3000:]
    ms2 = json.loads((out2 / "metadata.json").read_text())["multistart"]
    assert ms2["resumed"] == 4 and ms2["best_start_id"] == ms["best_start_id"]


def test_a_setting_without_a_petab_form_stops_the_sbmlsim_fit(tmp_path):
    _out, _conf, rc = _run(tmp_path, 2, flags=["--initial-condition-policy", "steady_state_all"], cores=1)
    assert rc != 0
    log = (tmp_path / "run.log").read_text() if (tmp_path / "run.log").exists() else ""
    assert "--fit-engine jax" in log and "steady_state_all" in log, log[-3000:]


def test_the_runner_fits_a_data_drive_run_with_sbmlsim(tmp_path):
    """tf_orphan_policy "data_drive" (N31): the driven TF's activity is an input of the PEtab problem; the fit runs and
    sbmlsim's cost differs from PhosKinTime's objective by one constant on every repeat."""
    out, _conf, rc = _run(tmp_path, 3, flags=["--tf-orphan-policy", "data_drive"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["regulators"]["data_driven"] and meta["multistart"]["engine"] == "sbmlsim"
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset
