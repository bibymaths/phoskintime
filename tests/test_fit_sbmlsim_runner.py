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


def test_the_runner_profiles_with_sbmlsim(tmp_path):
    """profile_likelihood with fit_engine "sbmlsim" (networkmodel.profiles_sbmlsim): the profile files the
    identifiability report and the bundle read; the threshold rule of the run (linear_fc_mse: chi2(1, .95) f_ref /
    n_eff); every point's objective is PhosKinTime's data term at the point's parameters; each profiled parameter
    gets a label; sbmlsim's own result is kept."""
    from scipy.stats import chi2

    from networkmodel.problem import load_problem

    out, _conf, rc = run_networkmodel(tmp_path, fit_engine="sbmlsim", optimizer=None, cores=4, profile=True,
                                      settings={"n_starts": 3, "profile_indices": '"0,1,5"'}, flags=["--seed", "3"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    prof = out / "profiles"
    ref = json.loads((prof / "profile_reference.json").read_text())
    assert ref["engine"] == "sbmlsim" and ref["usable"] and ref["observation_model"] == "linear_fc_mse"
    assert np.isclose(ref["threshold"], chi2.ppf(0.95, 1) * ref["f_ref"] / ref["n_eff"], rtol=1e-12)
    refinement = json.loads((prof / "profile_reference_refinement.json").read_text())
    assert refinement["rounds"] <= refinement["max_rounds"]
    s = pd.read_csv(prof / "profile_likelihood_summary.csv")
    assert set(s["parameter_index"]) <= {0, 1, 5} and len(s) > 3
    assert (prof / "sbmlsim_identifiability.json").is_file()

    pb = load_problem(out, prior_off=True, check=False)
    for _, r in s[s["success"]].iterrows():
        f = pb.value(np.asarray(json.loads(r["optimized_free_parameters"]), float), prior_off=True)
        assert abs(f - r["objective_value"]) <= 1e-6 * max(1.0, abs(f)), (r["parameter_name"], f, r["objective_value"])
    # after the refinement, no point beats the reference by more than the tolerance, except on unstable parameters
    beat = s[s["delta_objective"] < -refinement["tolerance"]]
    assert set(beat["parameter_name"]) <= set(refinement["unstable_parameters"]), beat

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["profiles"]["engine"] == "sbmlsim"
    labels = meta["parameter_status"]["identifiability"]
    assert labels and labels.get("profiles_run", True)
    table = pd.read_csv(out / "parameter_status.csv")
    profiled = set(s["parameter_name"])
    assert profiled <= set(table["parameter"])
    assert table[table["parameter"].isin(profiled)]["label"].notna().all()
