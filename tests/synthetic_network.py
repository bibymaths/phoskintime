"""A small synthetic networkmodel input set (no real data), for end-to-end runner tests (DECISIONS_S6 item 2).

Network:
- kinases K1 (also a protein with a site) and K2 (kinase only, measured protein);
- proteins with sites A (S_1, S_2), B (Y_4), K1 (T_3);
- TFs: A (a protein with sites, not an orphan) -> B; orphans T1 (mRNA and one own site, S_9), T2 (no data at all),
  T3 (protein data only).
- KinOpt: A S_2 has a vertex weight (K2 alpha 0). TFOpt: A's TF-level beta is negative, so B's TF row has a negative
  weight in networkmodel's reading (alpha x TF-level beta; .mx/reports/ALPHA_BETA_review.md).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTEIN_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
RNA_TIMES = [4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]


def _curve(t, amp, tau, base=1.0):
    t = np.asarray(t, float)
    return base * (1.0 + amp * (t / tau) * np.exp(1.0 - t / tau))


def write_inputs(folder: Path, *, flat_kinases: bool = False) -> dict[str, Path]:
    """``flat_kinases``: the kinases' protein data are constant, so the kinase drive is constant (an oracle case: under
    pre-equilibration the model then stays at rest and every predicted fold change is 1)."""
    folder.mkdir(parents=True, exist_ok=True)
    kin = pd.DataFrame({"GeneID": ["A", "A", "B", "K1"], "Psite": ["S_1", "S_2", "Y_4", "T_3"],
                        "Kinase": ["{K1}", "{K1, K2}", "{K1, K2}", "{K2}"]})
    tf = pd.DataFrame({"Source": ["T1", "T1", "T2", "T3", "A"], "Target": ["A", "B", "A", "K1", "B"]})
    ms_rows = []
    for gene, psite, amp, tau in [("A", "", 0.3, 30.0), ("B", "", -0.2, 60.0), ("K1", "", 0.5, 8.0),
                                  ("K2", "", 0.8, 4.0), ("T3", "", 0.4, 120.0), ("A", "S_1", 1.2, 4.0),
                                  ("A", "S_2", 0.7, 16.0), ("B", "Y_4", 0.9, 8.0), ("K1", "T_3", 1.5, 2.0),
                                  ("T1", "S_9", 0.6, 30.0)]:
        v = _curve(PROTEIN_TIMES, 0.0 if (flat_kinases and gene in ("K1", "K2") and not psite) else amp, tau,
                   base=2.0)
        ms_rows.append({"GeneID": gene, "Psite": psite, **{f"x{i + 1}": x for i, x in enumerate(v)}})
    rna_rows = []
    for gene, amp, tau in [("A", 0.6, 60.0), ("B", 0.4, 120.0), ("K1", -0.3, 30.0), ("T1", 1.0, 30.0)]:
        v = _curve(RNA_TIMES, amp, tau, base=3.0)
        rna_rows.append({"GeneID": gene, **{f"x{i + 1}": x for i, x in enumerate(v)}})
    paths = {"kinase_net": folder / "kinase_net.csv", "tf_net": folder / "tf_net.csv", "ms": folder / "ms.csv",
             "rna": folder / "rna.csv", "kinopt": folder / "kinopt_results.xlsx",
             "tfopt": folder / "tfopt_results.xlsx"}
    kin.to_csv(paths["kinase_net"], index=False)
    tf.to_csv(paths["tf_net"], index=False)
    pd.DataFrame(ms_rows).to_csv(paths["ms"], index=False)
    pd.DataFrame(rna_rows).to_csv(paths["rna"], index=False)
    kinopt = {
        "Alpha Values": pd.DataFrame({"Gene": ["A", "A", "A", "B", "B", "K1"],
                                      "Psite": ["S_1", "S_2", "S_2", "Y_4", "Y_4", "T_3"],
                                      "Kinase": ["K1", "K1", "K2", "K1", "K2", "K2"],
                                      "Alpha": [1.0, 1.0, 0.0, 0.7, 0.3, 1.0]}),
        # As in real KinOpt output: per kinase a protein row (empty Psite) and one row per own site; sum 1, signed.
        "Beta Values": pd.DataFrame({"Kinase": ["K1", "K1", "K2"], "Psite": [None, "T_3", None],
                                     "Beta": [-0.4, 1.4, 1.0]}),
        "Estimated": pd.DataFrame({"Gene": ["A"], "Psite": ["S_1"]}),
    }
    tfopt = {
        "Alpha Values": pd.DataFrame({"mRNA": ["A", "B", "A", "K1", "B"], "TF": ["T1", "T1", "T2", "T3", "A"],
                                      "Value": [0.6, 0.5, 0.4, 1.0, 0.5]}),
        # As in real TFOpt output: a TF-level row plus one row per TF site; sum 1 per TF, signed (A: -0.7 + 1.7).
        "Beta Values": pd.DataFrame({"TF": ["T1", "T1", "T2", "T3", "A", "A"],
                                     "PSite": [None, "S_9", None, None, None, "S_1"],
                                     "Value": [0.6, 0.4, 1.0, 1.0, -0.7, 1.7]}),
        "Estimated": pd.DataFrame({"mRNA": ["A"]}),
    }
    for key, sheets in (("kinopt", kinopt), ("tfopt", tfopt)):
        with pd.ExcelWriter(paths[key]) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
    return paths


def write_config(path: Path, *, model: str = "distributive", n_starts: int = 2, profile: bool = False,
                 profile_indices: str = "0", profile_grid_size: int = 3, extra: dict | None = None) -> Path:
    """config.toml with small run settings (only the values below change; every other value is the repository's)."""
    text = (ROOT / "config.toml").read_text(encoding="utf-8")

    def _set(key, value, text):
        new, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
        assert n == 1, key
        return new

    text = _set("n_starts", n_starts, text)
    text = _set("profile_likelihood", "true" if profile else "false", text)
    text = _set("profile_indices", f'"{profile_indices}"', text)
    text = _set("profile_grid_size", profile_grid_size, text)
    text = _set("default_model", f'"{model}"', text)
    text = _set("prior_file", f'"{(ROOT / "priors_lognormal.toml").as_posix()}"', text)
    if extra:
        lines = "".join(f"{k} = {v!r}\n".replace("'", '"') for k, v in extra.items())
        text = text.replace("[networkmodel]\n", "[networkmodel]\n" + lines, 1)
    path.write_text(text, encoding="utf-8")
    return path


def run_networkmodel(folder: Path, *, flags=(), model: str = "distributive", flat_kinases: bool = False,
                     max_iter: int = 5, until_payload: bool = False, timeout: int = 3000):
    """Run the networkmodel runner on the synthetic inputs in a fresh process; returns (output dir, config path,
    return code). Small settings: projected gradient, ``max_iter`` iterations, 2 starts.

    ``until_payload``: profiles on (parameter 0), and the run is stopped once it has written the rebuild payload
    (posterior_payload/, written after the fit and before the profile workers start); profile refits take minutes per
    grid point. The fit's outputs written up to then: network_*.csv, observations_scaled/, optimization/,
    metadata.json (regulators, effective_settings)."""
    import os
    import signal
    import subprocess
    import sys
    import time

    p = write_inputs(folder / "in", flat_kinases=flat_kinases)
    conf = write_config(folder / "config.toml", model=model, profile=until_payload)
    out = folder / "out"
    cmd = [sys.executable, "-m", "networkmodel.runner", "--conf", str(conf), "--kinase-net", str(p["kinase_net"]),
           "--tf-net", str(p["tf_net"]), "--ms", str(p["ms"]), "--phospho", str(p["ms"]), "--rna", str(p["rna"]),
           "--kinopt", str(p["kinopt"]), "--tfopt", str(p["tfopt"]), "--output-dir", str(out), "--cores", "1",
           "--max-iter", str(max_iter), "--optimizer", "projected_gradient", *flags]
    env = dict(os.environ, MPLBACKEND="Agg")
    log = open(folder / "run.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    try:
        while proc.poll() is None:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"runner did not finish in {timeout} s")
            if until_payload and (out / "profile_workers").is_dir():  # payload complete; profile workers started
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
                return out, conf, 0
            time.sleep(2)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    return out, conf, proc.returncode


REBUILD_SCRIPT = r'''
import json, sys
import numpy as np
from networkmodel.PosteriorObjective import build_networkmodel_posterior_context

ctx = build_networkmodel_posterior_context(sys.argv[1], sys.argv[2], prior_off=False)
problem = ctx.objective_fun.__self__
s = problem.sys
drive = getattr(s, "tf_drive", None)
ld = problem.loss_data
json.dump({
    "proteins": list(s.idx.proteins), "kinases": list(s.idx.kinases),
    "W": np.asarray(s.W_global.toarray()).tolist(), "tf_mat": np.asarray(s.tf_mat.toarray()).tolist(),
    "sites": [[str(x) for x in row] for row in s.idx.sites],
    "tf_drive": None if drive is None else {"names": list(drive.names), "grid": np.asarray(drive.grid).tolist(),
                                            "values": np.asarray(drive.values).tolist()},
    "ic_policy": str(getattr(s, "ic_policy", "data")),
    "n_obs": {m: int(len(ld.get(f"obs_{k}", []))) for m, k in (("protein", "prot"), ("rna", "rna"), ("phospho", "pho"))},
    "objective_at_theta0": float(ctx.objective_fun(ctx.theta0)),
}, open(sys.argv[3], "w"))
'''


def rebuild(out: Path, conf: Path, dest: Path, timeout: int = 1800) -> dict:
    """Rebuild the run's objective the way profile/posterior workers do (PosteriorObjective) and dump its network."""
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(conf), MPLBACKEND="Agg")
    payload = out / "posterior_payload" / "posterior_run_config.json"
    proc = subprocess.run([sys.executable, "-c", REBUILD_SCRIPT, str(payload), str(dest / "rebuild_chain"),
                           str(dest / "rebuild.json")], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=timeout)
    (dest / "rebuild.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((dest / "rebuild.json").read_text())
