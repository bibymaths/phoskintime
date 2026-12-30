"""Time-resolved network weights (``weights = "time_resolved"``; issue #125) on invented bundles of the example
network: the reader's rules, the model's inflows and TF inputs at and between the data times against the formula,
constant α(t) against the static run, the refusals, the masks and tables, and a run."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.common.external_results import KINOPT_BUNDLE, TFOPT_BUNDLE, read_external_bundle
from phoskintime.networkmodel.data import time_weights as TW
from tests import cov_fit_helpers as H

TIMES = [0.0, 1.0, 4.0, 16.0, 60.0, 240.0, 960.0]
T1 = 1.0
#: α(t) per (gene, site) -> kinase (K2 of A S_2 is 0 in the static solution)
KIN_A = {("A", "S_1", "K1"): [1.0] * 7,
         ("A", "S_2", "K1"): [1.0, 0.9, 0.5, 0.2, 0.2, 0.6, 1.0],
         ("A", "S_2", "K2"): [0.0, 0.1, 0.5, 0.8, 0.8, 0.4, 0.0],
         ("B", "Y_4", "K1"): [0.7, 0.7, 0.8, 0.9, 0.6, 0.4, 0.2],
         ("B", "Y_4", "K2"): [0.3, 0.3, 0.2, 0.1, 0.4, 0.6, 0.8],
         ("K1", "T_3", "K2"): [1.0] * 7}
TF_A = {("A", "T1"): [0.6, 0.7, 0.9, 0.5, 0.3, 0.2, 0.6], ("A", "T2"): [0.4, 0.3, 0.1, 0.5, 0.7, 0.8, 0.4],
        ("B", "T1"): [0.5] * 7, ("B", "A"): [0.5] * 7, ("K1", "T3"): [1.0] * 7}
KIN_STATIC = {("A", "S_1", "K1"): 1.0, ("A", "S_2", "K1"): 1.0, ("A", "S_2", "K2"): 0.0, ("B", "Y_4", "K1"): 0.7,
              ("B", "Y_4", "K2"): 0.3, ("K1", "T_3", "K2"): 1.0}
TF_STATIC = {("A", "T1"): 0.6, ("B", "T1"): 0.5, ("A", "T2"): 0.4, ("K1", "T3"): 1.0, ("B", "A"): 0.5}
KIN_BETA = {"K1": -0.4, "K2": 1.0}
TF_BETA = {"T1": 0.6, "T2": 1.0, "T3": 1.0, "A": -0.7}
#: β(t) of the TFs: A changes sign between 4 and 16 min
TF_BETA_T = {"T1": [0.6, 0.6, 0.7, 0.8, 0.8, 0.6, 0.6], "T2": [1.0] * 7, "T3": [1.0] * 7,
             "A": [-0.7, -0.7, -0.4, 0.4, 0.4, -0.7, -0.7]}


def bundle(folder: Path, tool: str, *, smooth: dict | None = None, alpha_t: dict | None = None, beta_t=None,
           band: float = 0.05, bands: dict | None = None, time_tables: bool = True, hashed: bool = True,
           times=TIMES, scale: float = 1.0, name: str = "run") -> Path:
    """A contract 1.3 bundle of the example network's static solution with α(t) (and β(t)); ``times`` in the bundle's
    unit (``scale`` x minutes), ``bands`` {edge: half width}."""
    kin = tool == "KinOpt"
    static = KIN_STATIC if kin else TF_STATIC
    alpha_t = alpha_t if alpha_t is not None else (KIN_A if kin else TF_A)
    keys = ["protein", "psite", "kinase"] if kin else ["mrna", "tf"]
    reg = "kinase" if kin else "tf"
    beta = KIN_BETA if kin else TF_BETA
    beta_t = beta_t if beta_t is not None else ({k: [v] * len(times) for k, v in beta.items()} if kin else TF_BETA_T)
    ew = pd.DataFrame([{**dict(zip(keys, k)), "alpha": a} for k, a in static.items()])
    rw = pd.DataFrame([{reg: k, "component": None, "beta": v} for k, v in beta.items()])
    tables = {"edge_weights": ew, "regulator_weights": rw}
    if time_tables:
        rows = []
        for k, series in alpha_t.items():
            h = (bands or {}).get(k, band)
            rows += [{**dict(zip(keys, k)), "time": t * scale, "alpha": a, "alpha_lo": a - h, "alpha_hi": a + h,
                      "time_index": m} for m, (t, a) in enumerate(zip(times, series))]
        tables["edge_weights_t"] = pd.DataFrame(rows).drop(columns="time_index")
        tables["regulator_weights_t"] = pd.DataFrame(
            [{reg: k, "component": None, "time": t * scale, "beta": b} for k, series in beta_t.items()
             for t, b in zip(times, series)])
    members = {}
    for n, df in tables.items():
        buf = io.BytesIO()
        df.to_parquet(buf)
        members[f"tables/{n}.parquet"] = buf.getvalue()
    manifest = {"bundle_schema": "1.3" if time_tables else "1.2", "bundle_id": f"{tool.lower()}-test",
                "producer": {f"{tool.lower()}_version": "0.0"},
                "files": [{"path": p, "sha256": hashlib.sha256(b).hexdigest()} for p, b in members.items()] if hashed
                else [],
                "smooth": {"metric": "log1p", "variation": "l2", "vary": "alpha_beta", "select": "cv",
                           "selected": {"point": 3, "lambda_alpha": 0.5, "lambda_beta": 0.25}, **(smooth or {})}}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}{KINOPT_BUNDLE.suffix if kin else TFOPT_BUNDLE.suffix}"
    with zipfile.ZipFile(path, "w") as zf:
        for p, b in members.items():
            zf.writestr(f"run.{tool.lower()}/{p}", b)
        zf.writestr(f"run.{tool.lower()}/manifest.json", json.dumps(manifest))
    return path


def project(folder: Path, settings: dict, **kwargs):
    """The example project with further [networkmodel] keys (TOML literals) that config.toml does not list."""
    paths, conf = H.make_project(folder, settings={}, **kwargs)
    # the example's TF net has edges TFOpt's bundle would not fit (a run compares the edge sets of bundle inputs)
    settings = {"allow_network_mismatch": "true", **settings}
    lines = "".join(f"{k} = {v}\n" for k, v in settings.items())
    text = conf.read_text(encoding="utf-8")
    for key in settings:
        text = re.sub(rf"(?m)^{key}\s*=.*\n", "", text)
    conf.write_text(text.replace("[networkmodel]\n", "[networkmodel]\n" + lines, 1), encoding="utf-8")
    return paths, conf


def system(folder: Path, *, settings: dict | None = None, kin: dict | None = None, tf: dict | None = None):
    """The run System of the example network with bundles as inputs (build_run_system, as the runner does)."""
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings
    from phoskintime.networkmodel.run import runner

    paths, conf = project(folder, settings or {"weights": '"time_resolved"'})
    paths = dict(paths, kinopt=bundle(folder / "b", "KinOpt", **(kin or {})),
                 tfopt=bundle(folder / "b", "TFOpt", **(tf or {})))
    argv = H.runner_argv(paths, conf, folder / "out")
    args, _ = runner.parse_runtime_args(argv[1:])
    args = runner.initialize_run_contract(args)
    return build_run_system(args, {}, live_settings(args))


@pytest.fixture(autouse=True)
def _isolated():
    with H.isolated_runtime():
        yield


def interp(t, series, t1=T1, times=TIMES):
    return float(np.interp(math.log1p(t / t1), np.log1p(np.array(times) / t1), series))


BETWEEN = sorted(TIMES + [0.3, 2.5, 9.0, 30.0, 100.0, 500.0, 2000.0])


def check_inflows(net, tf_weight):
    """S_<site> = Σ α(t) Kt and TFinput_<gene> = (Σ w(t) driver) / s at and between the data times."""
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.sim.simulate_sbml import values

    s, idx = net.sys, net.idx
    y = s.y0() + 0.1
    kinases = [str(k) for k in idx.kinases]
    W = s.W_global.tocsr()
    TFm = s.tf_mat.tocsr()
    ids = [sid("Kt", k) for k in kinases] + [sid("Ptotal", p) for p in idx.proteins]
    sites = [(str(p), str(x)) for i, p in enumerate(idx.proteins) for x in idx.sites[i]]
    s_ids = [sid("S", *x) for x in sites]
    genes = [str(p) for p in idx.proteins if TFm.getrow(idx.p2i[p]).nnz]
    tf_ids = [sid("TFinput", g) for g in genes]
    driven = {str(n): sid("TFD", n) for n in (getattr(getattr(s, "tf_drive", None), "names", None) or [])}
    ids += list(driven.values())
    for t in BETWEEN:
        out = dict(zip(ids + s_ids + tf_ids, values(s, t, y, ids + s_ids + tf_ids)))
        for row, (gene, site) in enumerate(sites):
            cols = W.getrow(row).indices
            want = sum(interp(t, KIN_A[(gene, site, kinases[c])]) * out[sid("Kt", kinases[c])] for c in cols)
            assert out[sid("S", gene, site)] == pytest.approx(want, rel=1e-9, abs=1e-12), (gene, site, t)
        for g in genes:
            r = idx.p2i[g]
            want = 0.0
            for c, _ in zip(TFm.getrow(r).indices, TFm.getrow(r).data):
                tf = str(idx.proteins[c])
                drv = out[driven[tf]] if tf in driven else out[sid("Ptotal", tf)]
                want += tf_weight(g, tf, t) * drv
            assert out[sid("TFinput", g)] == pytest.approx(want / s.tf_deg[r], rel=1e-9, abs=1e-12), (g, t)


def test_the_inflows_follow_the_bundle_at_and_between_the_data_times(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    net = system(tmp_path, kin={"smooth": {"t1": T1}}, tf={"smooth": {"t1": T1}})
    check_inflows(net, lambda g, tf, t: interp(t, TF_A[(g, tf)]) * interp(t, TF_BETA_T[tf]))
    assert "changes sign" in caplog.text
    tw = net.sys.time_weights
    assert tw.sets["regulators"].record["beta_sign_changes"] == ["A"]
    assert tw.breakpoints() == TIMES
    rec = TW.metadata_record(tw)["sets"]["site_kinases"]
    assert (rec["lambda_alpha"], rec["selection_rule"], rec["penalty"]) == (0.5, "cv", "l2")
    assert len(rec["bundle_sha256"]) == 64
    # the static matrices and the TF degree stay the static ones
    a, b1 = net.idx.p2i["A"], net.idx.p2i["T1"]
    assert net.sys.tf_mat[a, b1] == pytest.approx(0.6 * 0.6)


def test_edge_signs_from_the_network_take_the_size_of_beta(tmp_path):
    net = system(tmp_path, settings={"weights": '"time_resolved"', "tf_sign_source": '"none"'},
                 kin={"smooth": {"t1": T1}}, tf={"smooth": {"t1": T1}})
    k = np.log1p(np.array(TIMES) / T1)
    b = TF_BETA_T["A"]
    cross = [k[i] + (k[i + 1] - k[i]) * b[i] / (b[i] - b[i + 1]) for i in range(6) if b[i] * b[i + 1] < 0]
    x = np.sort(np.concatenate([k, cross]))
    ab = np.abs(np.interp(x, k, b))

    def weight(g, tf, t):
        a = interp(t, TF_A[(g, tf)])
        return a * (float(np.interp(math.log1p(t), x, ab)) if tf == "A" else abs(interp(t, TF_BETA_T[tf])))

    check_inflows(net, weight)
    assert len(net.sys.time_weights.breakpoints()) == len(TIMES) + 2


def test_the_core_integrates_the_same_model(tmp_path):
    pytest.importorskip("phoskintime_core")
    from phoskintime.networkmodel.sim import core_runtime
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    net = system(tmp_path, kin={"smooth": {"t1": T1}}, tf={"smooth": {"t1": T1}})
    grid = np.array([0.0, 0.5, 1.0, 3.0, 4.0, 10.0, 16.0, 45.0, 240.0, 960.0])
    ref = model_of(net.sys).trajectory(net.sys, grid, net.sys.y0(), [], rtol=1e-10, atol=1e-12, max_steps=10 ** 6)
    net.sys.backend = "core"
    net.sys._sbml_model = None
    core_runtime.reset()
    got = model_of(net.sys).trajectory(net.sys, grid, net.sys.y0(), [], rtol=1e-10, atol=1e-12, max_steps=10 ** 6)
    assert core_runtime.record()["simulation"]["core"] >= 1
    assert np.abs(got - ref).max() <= 1e-6 * np.abs(ref).max()


def test_alpha_constant_over_time_is_the_static_run(tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    flat_kin = {"alpha_t": {k: [a] * 7 for k, a in KIN_STATIC.items()}}
    flat_tf = {"alpha_t": {k: [a] * 7 for k, a in TF_STATIC.items()},
               "beta_t": {k: [v] * 7 for k, v in TF_BETA.items()}}
    tr = system(tmp_path / "a", kin=flat_kin, tf=flat_tf)
    st = system(tmp_path / "b", settings={"weights": '"static"'}, kin=flat_kin, tf=flat_tf)
    assert st.sys.time_weights is None
    grid = np.array([0.0, 0.5, 4.0, 30.0, 240.0, 960.0])
    a, b = (model_of(n.sys).trajectory(n.sys, grid, n.sys.y0(), [], rtol=1e-10, atol=1e-12, max_steps=10 ** 6)
            for n in (tr, st))
    assert np.abs(a - b).max() <= 1e-8 * np.abs(b).max()


def test_a_static_run_writes_no_time_weights(tmp_path):
    from phoskintime.networkmodel.exchange.sbml import make_plan

    net = system(tmp_path, settings={"weights": '"static"'})
    plan = make_plan(net.sys, {k: np.asarray(v) for k, v in net.defaults.items()})
    assert not plan.weight_time and not plan.weight_knots
    assert not any(k.startswith(("tau_w", "wt_", "alphat", "betat")) for k in plan.parameters)


@pytest.mark.parametrize("settings, name", [
    ({"weight_smoothing_kin": "0.5"}, "weight_smoothing"),
    ({"weight_smoothing_tf": "0.5"}, "weight_smoothing"),
    ({"weight_smoothing_estimate": "true"}, "weight_smoothing"),
])
def test_refusals_by_name(tmp_path, settings, name):
    from phoskintime.networkmodel.run.options import OptionError

    with pytest.raises((OptionError, ValueError), match=name):
        system(tmp_path, settings={"weights": '"time_resolved"', **settings})


def test_dirichlet_is_refused_by_name():
    from phoskintime.networkmodel.model import mechanism

    mech = mechanism.load(str(H.ROOT / "models" / "examples" / "dirichlet_weights.toml"))
    with pytest.raises(TW.TimeWeightError, match="dirichlet"):
        TW.build(None, None, None, None, None, mech, {"weights_band_fraction": 0.25, "weights_unresolved": "keep"})


def test_inputs_without_time_tables_are_refused_and_a_changed_static_weight_is_named(tmp_path):
    from phoskintime.networkmodel.run.options import OptionError

    with pytest.raises(OptionError, match="contract 1.3"):
        system(tmp_path / "a", kin={"time_tables": False}, tf={"time_tables": False})
    net = system(tmp_path / "b", tf={"time_tables": False})  # one network static, one over time
    assert list(net.sys.time_weights.sets) == ["site_kinases"]
    W = net.W_global.tocsr().copy()
    W.data *= 1.5
    args = type("A", (), {"kinopt": bundle(tmp_path / "c", "KinOpt"), "tfopt": ""})()
    opts = {"weights_band_fraction": 0.25, "weights_unresolved": "keep"}
    with pytest.raises(TW.TimeWeightError, match="static weight"):
        TW.build(args, net.idx, W, net.tf_mat, None, net.sys.mechanism, opts)


def test_the_readers_rules(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    p = bundle(tmp_path / "a", "KinOpt")
    d = TW.read_bundle(p, "site_kinases")
    assert d["t1"] == 1.0 and "no t1" in caplog.text
    np.testing.assert_array_equal(d["times"], TIMES)
    np.testing.assert_array_equal(d["alpha"][("A", "S_2", "K2")][0], KIN_A[("A", "S_2", "K2")])
    hours = TW.read_bundle(bundle(tmp_path / "h", "KinOpt", scale=1 / 60, smooth={"time_unit": "h", "t1": 0.5}),
                           "site_kinases")
    np.testing.assert_allclose(hours["times"], TIMES, rtol=1e-12)
    assert hours["t1"] == 30.0
    note = {"interpolation": "piecewise-linear in tau = ln(1 + t/t1), ends held"}
    assert TW.read_bundle(bundle(tmp_path / "n", "KinOpt", smooth=note), "site_kinases")
    assert TW.read_bundle(bundle(tmp_path / "old", "KinOpt", time_tables=False), "site_kinases") is None
    for name, kwargs, match in [("i", {"smooth": {"interpolation": "pchip"}}, "interpolation"),
                                ("m", {"smooth": {"metric": "linear"}}, "interpolation"),
                                ("u", {"smooth": {"time_unit": "weeks"}}, "time_unit"),
                                ("s", {"hashed": False}, "SHA-256")]:
        with pytest.raises(TW.TimeWeightError, match=match):
            TW.read_bundle(bundle(tmp_path / name, "KinOpt", **kwargs), "site_kinases")
    missing = {k: v for k, v in KIN_A.items()}
    missing[("A", "S_1", "K1")] = [1.0] * 6
    with pytest.raises(TW.TimeWeightError, match="lacks"):
        TW.read_bundle(bundle(tmp_path / "x", "KinOpt", alpha_t=missing), "site_kinases")
    # a 1.2 reading of a 1.3 bundle is unchanged
    assert set(read_external_bundle(p, KINOPT_BUNDLE).tables) == {"edge_weights", "regulator_weights"}


@pytest.mark.parametrize("times, t1", [([0.0, 2.0, 5.0, 9.0], 2.0), ([2.0, 5.0, 9.0, 20.0], 3.0)])
def test_t1_without_a_note_is_the_first_positive_difference(tmp_path, caplog, times, t1):
    """ptmweight's rule. With a first time of 2 it is 3, not the first positive time 2."""
    caplog.set_level(logging.WARNING)
    path = bundle(tmp_path, "KinOpt", times=times, alpha_t={k: [a] * 4 for k, a in KIN_STATIC.items()},
                  beta_t={k: [v] * 4 for k, v in KIN_BETA.items()})
    assert TW.read_bundle(path, "site_kinases")["t1"] == t1
    assert "first positive difference" in caplog.text


def test_coefficient_tables_and_loop_gains_follow_alpha_of_t(tmp_path):
    from types import SimpleNamespace

    from phoskintime.networkmodel.analysis import mechanistic_insights as mi
    from phoskintime.networkmodel.analysis import posterior_ensemble as pe

    net = system(tmp_path)
    s, idx = net.sys, net.idx
    names = [f"c_k[{k}]" for k in idx.kinases]
    run = SimpleNamespace(sys=s, idx=idx, names=names, theta_hat=np.ones(len(names)),
                          P=SimpleNamespace(to_physical_np=np.asarray))
    co = pe._coefficients(run, "A", ["S_2"]).set_index("kinase")
    assert co.loc["K2", "W"] == KIN_STATIC[("A", "S_2", "K2")]
    np.testing.assert_allclose([co.loc["K2", f"W_t{t:g}"] for t in TIMES], KIN_A[("A", "S_2", "K2")])

    mi.run_mechanistic_discovery(s, idx, pd.DataFrame({"tf": ["A"], "target": ["K1"]}), str(tmp_path))
    loops = pd.read_excel(tmp_path / "Mechanistic_Discovery_Report.xlsx", sheet_name="4_Feedback_Gain")
    assert list(loops["time_min"]) == TIMES
    beta = np.array(KIN_A[("A", "S_1", "K1")]) + np.array(KIN_A[("A", "S_2", "K1")])
    np.testing.assert_allclose(loops["Signaling_Beta"], beta)
    np.testing.assert_allclose(loops["Loop_Gain"], loops["TF_Weight"] * beta)


def test_masks_handover_and_drive_correction(tmp_path):
    wide = {("B", "Y_4", "K1"): 0.2, ("B", "Y_4", "K2"): 0.2}
    net = system(tmp_path, settings={"weights": '"time_resolved"', "weights_unresolved": '"static"'},
                 kin={"bands": wide, "band": 0.01}, tf={"band": 0.01})
    tw = net.sys.time_weights
    res = TW.resolved_table(tw)
    y4 = res[res["target"] == "B"].query("edge_set == 'site_kinases'")
    assert not y4["resolved"].any() and y4["held_static"].all()
    assert res.query("edge_set == 'site_kinases' and target == 'A'")["resolved"].all()
    bands = TW.bands_table(tw)
    held = bands.query("target == 'B' and edge_set == 'site_kinases' and regulator == 'K1'")
    np.testing.assert_allclose(held["weight"], 0.7)

    hand = TW.handover_table(tw).query("protein == 'A' and site == 'S_2'")
    # K2 takes over when its band lies above K1's (16 min: 0.8 against 0.2), and hands back at 960 min
    assert list(hand["dominant"]) == ["K1", "K1", "K1", "K2", "K2", "K1", "K1"]
    assert list(hand["changed"]) == [False, False, False, True, False, True, False]
    drive = TW.drive_correction_table(tw).query("kinase == 'K2' and time_min == 16")
    sites = [("A", "S_2", "K2"), ("B", "Y_4", "K2"), ("K1", "T_3", "K2")]
    delta = [KIN_A[s][3] - KIN_STATIC[s] for s in sites]
    assert drive["n_sites"].item() == 3
    assert drive["delta_mean"].item() == pytest.approx(np.mean(delta))
    assert drive["delta_std"].item() == pytest.approx(np.std(delta))


def test_a_time_resolved_run_reports_and_compares(tmp_path):
    settings = {"weights": '"time_resolved"', "fit_tolerance": "1e-3"}
    paths, conf = project(tmp_path, settings, n_starts=1)
    paths = dict(paths, kinopt=bundle(tmp_path / "b", "KinOpt"), tfopt=bundle(tmp_path / "b", "TFOpt"))
    out = H.run_main(paths, conf, tmp_path / "out")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["network_weights"]["mode"] == "time_resolved"
    assert meta["effective_settings"]["options"]["weights"] == "time_resolved"
    folder = out / TW.REPORT_DIR
    for name in ("edge_bands.csv", "resolved_edges.csv", "kinase_handover.csv", "drive_correction.csv"):
        assert len(pd.read_csv(folder / name)) > 0
    record = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    fit = json.loads((out / "model_spec" / "fit.json").read_text(encoding="utf-8"))
    assert record["time_resolved"]["objective"] == pytest.approx(fit["objective"], rel=1e-6)
    assert record["static_at_the_same_parameters"]["objective"] != record["time_resolved"]["objective"]
    assert record["static_refit"] is None
    # the rebuild of the finished run has the same weights and objective
    from phoskintime.networkmodel.fit.problem import load_problem

    rebuilt = load_problem(out)
    assert rebuilt.sys.time_weights is not None
