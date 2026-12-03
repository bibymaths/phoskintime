"""tools/cbc_dec_26.py: no EGFR specifics, figure-name validation, skipping with a recorded reason, and (with
PHOSKINTIME_E2E=1) every figure for protein "A" of a synthetic run with an MCMC posterior."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cbc_dec_26.py"


def _module():
    spec = importlib.util.spec_from_file_location("cbc_dec_26", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cbc_dec_26"] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def test_no_egfr_literal_and_no_hard_coded_sites():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "egfr" not in text.lower()
    assert "SITES" not in text
    # a quoted site name such as "S_991", 'Y_4' or "S1166"
    assert not re.findall(r"""["'][STY]_?\d+["']""", text)


def test_fifteen_figure_names_and_their_validation():
    m = _module()
    assert len(m.FIGURES) == 15
    assert m.figure_names("all") == list(m.FIGURES)
    assert m.figure_names(["steady_state", "fit_dense"]) == ["fit_dense", "steady_state"]
    with pytest.raises(ValueError, match=r"unknown figure name\(s\) \['bogus'\].*valid names"):
        m.figure_names(["fit_dense", "bogus"])


def _tiny_run(root: Path) -> Path:
    """The five core tables of a two-site, one-kinase network (no model, no posterior, no multistart table)."""
    tab = root / "tables"
    tab.mkdir(parents=True)
    times = [0.0, 1.0, 4.0, 16.0]
    u = np.array([1.0, 1.5, 1.2, 1.0])
    ck = 0.2
    rows, srows = [], []
    for site in ("X_1", "X_2"):
        for t, uu in zip(times, u):
            rows.append(("Phosphorylation", "P", site, t, 1.0 + 0.1 * t / 16, 1.0 + 0.08 * t / 16))
            srows.append(("P", site, t, ck * uu))
    for t in times:
        rows.append(("Protein", "P", np.nan, t, 1.0, 1.0))
    pd.DataFrame(rows, columns=["type", "protein", "psite", "time", "fc_obs", "fc_pred"]).to_csv(
        tab / "model_trajectories.csv", index=False)
    pd.DataFrame(srows, columns=["protein", "psite", "time", "S"]).to_csv(tab / "S_rates_picked.csv", index=False)
    pd.DataFrame({"Site": ["P_X_1", "P_X_2"], "Kinase": ["K", "K"], "Weight": [1.0, 1.0]}).to_csv(
        tab / "network_W_global.csv", index=False)
    pd.DataFrame([u], index=["K"], columns=[f"t_{t}" for t in times]).to_csv(tab / "network_kinase_inputs.csv")
    pd.DataFrame({"Kinase": ["K"], "Activity_Scale_ck": [ck]}).to_csv(tab / "model_parameters_kinases.csv",
                                                                      index=False)
    return root


def test_missing_inputs_skip_the_figure_with_a_reason(tmp_path):
    m = _module()
    run = _tiny_run(tmp_path / "run")
    cfg = {"proteins": ["P"], "sites": "all", "dense_points": 50, "output": "figs", "preview_png": False,
           "figures": ["fit_dense", "posterior", "multistart", "kinase_contributions"]}
    man = m.draw(run, cfg, ROOT / "configs" / "config.toml")
    out = run / "figs"
    assert (out / "P_fit_dense.pdf").is_file() and (out / "P_kinase_contributions.pdf").is_file()
    skipped = {s["figure"]: s["reason"] for s in man["figures_skipped"]}
    assert set(skipped) == {"posterior", "multistart"}
    assert "mcmc/P/" in skipped["posterior"] and "multistart_summary.csv" in skipped["multistart"]
    on_disk = json.loads((out / "reproduction_manifest.json").read_text())
    assert on_disk["figures_skipped"] == man["figures_skipped"]
    assert "tables/model_trajectories.csv" in on_disk["inputs_sha256"]
    with pytest.raises(ValueError, match="not in the run"):
        m.draw(run, {**cfg, "proteins": ["Q"]}, ROOT / "configs" / "config.toml")
    with pytest.raises(ValueError, match="not sites of"):
        m.draw(run, {**cfg, "sites": ["Z_9"]}, ROOT / "configs" / "config.toml")


e2e = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner run: PHOSKINTIME_E2E=1")


@e2e
def test_every_figure_for_a_non_egfr_protein_of_a_synthetic_run(tmp_path):
    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(
        tmp_path, flags=["--seed", "3", "--observation-model", "log_fc_gaussian", "--prior-file",
                         str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "mcmc"],
        settings={"n_starts": 2, "laplace_draws": 50, "proteins": '["A"]', "min_steps": 100, "max_steps": 200,
                  "checkpoint_every": 50, "walkers_per_dim": 2})
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    cbc = tmp_path / "cbc.toml"
    cbc.write_text('[analysis.cbc_dec_26]\nproteins = ["A"]\nsites = "all"\ndense_points = 500\n'
                   'output = "cbc_dec_26"\nfigures = "all"\npreview_png = true\n', encoding="utf-8")
    done = subprocess.run([sys.executable, str(SCRIPT), "--run", str(out), "--conf", str(cbc)], cwd=ROOT,
                          capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"})
    assert done.returncode == 0, done.stderr[-3000:]
    figs = out / "cbc_dec_26"
    expected = ["A_fit_dense", "A_site_drive", "goodness_of_fit_all_layers", "A_goodness_of_fit",
                "residuals_by_time_and_protein", "rmse_by_layer_and_site", "multistart_objective",
                "network_drive_heatmap", "kinase_activity_vs_drive", "A_kinase_contributions",
                "steady_state_dominant_kinase", "time_resolved_kinase_leadership", "relative_drive",
                "error_by_protein", "A_posterior_marginals", "A_steady_state"]
    for name in expected:
        assert (figs / f"{name}.pdf").is_file(), name
        assert (figs / f"{name}.png").is_file(), name
    assert (figs / "A_corner.png").is_file()
    man = json.loads((figs / "reproduction_manifest.json").read_text())
    assert man["figures_skipped"] == []
    assert {w["figure"] for w in man["figures_written"]} == set(_module().FIGURES)
    assert {f"{n}.pdf" for n in expected} <= set(man["files"])
    assert "mcmc/A/posterior_samples.csv" in man["inputs_sha256"]
    assert "mcmc/A/laplace_vs_mcmc.csv" in man["inputs_sha256"]  # the Laplace marginal the protein's MCMC targets
    assert man["model_config_file"] == str(conf.resolve()) or Path(man["model_config_file"]).name == "config.toml"
