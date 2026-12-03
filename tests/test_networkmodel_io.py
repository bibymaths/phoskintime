"""A1 (final phase): the one ingestion path phoskintime.networkmodel.io.load_data and its options.

Replaces tests/test_networkmodel_io_wide_ms.py: the wide-MS branch it tested was dead (process_and_scale_raw_data
always returns tidy data) and was removed."""
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PT = np.array([0.0, 2.5, 7.5])
RT = np.array([4.0, 8.0])


@pytest.fixture(autouse=True)
def _quiet_logger(monkeypatch):
    import phoskintime.networkmodel.io as io_mod

    monkeypatch.setattr(io_mod, "logger", logging.getLogger("test_networkmodel_io"))


def _inputs(tmp_path, *, kin_rows=None, tf_rows=None, ms_extra_col=False, kinopt=True, tfopt=True):
    kin = tmp_path / "kin.csv"
    pd.DataFrame(kin_rows or {"GeneID": ["egfr", "EGFR", "B"], "Psite": ["Y_1068", "S_2", "T_3"],
                              "Kinase": ["{SRC, K2}", "{SRC}", "{K2}"]}).to_csv(kin, index=False)
    tf = tmp_path / "tf.csv"
    pd.DataFrame(tf_rows or {"Source": ["ELK1", "ELK1", "T9"], "Target": ["EGFR", "B", "EGFR"]}).to_csv(tf, index=False)
    ms = tmp_path / "ms.csv"
    cols = {"GeneID": ["egfr", "EGFR", "SRC"], "Psite": ["", "Y_1068", None],
            "x1": [2.0, 4.0, 1.0], "x2": [3.0, 2.0, 2.0], "x3": [4.0, np.nan, 3.0]}
    if ms_extra_col:
        cols["x4"] = [1.0, 1.0, 1.0]
    pd.DataFrame(cols).to_csv(ms, index=False)
    rna = tmp_path / "rna.csv"
    pd.DataFrame({"GeneID": ["egfr"], "x1": [2.0], "x2": [4.0]}).to_csv(rna, index=False)
    paths = dict(kinase_net=str(kin), tf_net=str(tf), ms=str(ms), rna=str(rna), kinopt=None, tfopt=None)
    if kinopt:
        p = tmp_path / "kinopt.xlsx"
        with pd.ExcelWriter(p) as w:
            pd.DataFrame({"Gene": ["EGFR", "EGFR"], "Psite": ["Y_1068", "Y_1068"], "Kinase": ["SRC", "K2"],
                          "Alpha": [0.75, 0.25]}).to_excel(w, sheet_name="Alpha Values", index=False)
            pd.DataFrame({"Kinase": ["SRC", "SRC", "K2"], "Psite": [None, "Y_1", None],
                          "Beta": [0.4, 0.6, 1.0]}).to_excel(w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"Gene": ["EGFR"], "Psite": ["Y_1068"]}).to_excel(w, sheet_name="Estimated", index=False)
        paths["kinopt"] = str(p)
    if tfopt:
        p = tmp_path / "tfopt.xlsx"
        with pd.ExcelWriter(p) as w:
            pd.DataFrame({"mRNA": ["EGFR", "B"], "TF": ["ELK1", "ELK1"],
                          "Value": [0.5, 0.3]}).to_excel(w, sheet_name="Alpha Values", index=False)
            pd.DataFrame({"TF": ["ELK1", "ELK1", "T9"], "PSite": [None, "S_1", None], "Value": [-0.5, 1.5, 1.0],
                          "Source": ["protein", "site", "mrna"]}).to_excel(w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"mRNA": ["EGFR"]}).to_excel(w, sheet_name="Estimated", index=False)
        paths["tfopt"] = str(p)
    return paths


def _args(paths, **opts):
    return SimpleNamespace(**paths, scaling_method="raw", time_points_protein=PT, time_points_rna=RT, **opts)


def test_load_data_tidy_path_and_identifiers(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    kin, tf, prot, pho, rna, kb, tb = io_mod.load_data(_args(_inputs(tmp_path)))
    # time-major (the melt order of process_and_scale_raw_data, unchanged)
    assert prot.to_dict("list") == {"protein": ["EGFR", "SRC"] * 3, "time": [0.0, 0.0, 2.5, 2.5, 7.5, 7.5],
                                    "fc": [2.0, 1.0, 3.0, 2.0, 4.0, 3.0]}
    assert pho.to_dict("list") == {"protein": ["EGFR"] * 2, "psite": ["Y_1068"] * 2, "time": [0.0, 2.5],
                                   "fc": [4.0, 2.0]}  # NaN at x3 dropped (counted)
    assert rna.to_dict("list") == {"protein": ["EGFR", "EGFR"], "time": [4.0, 8.0], "fc": [2.0, 4.0]}
    assert set(map(tuple, kin[["protein", "psite", "kinase"]].to_numpy())) == {
        ("EGFR", "Y_1068", "SRC"), ("EGFR", "Y_1068", "K2"), ("EGFR", "S_2", "SRC"), ("B", "T_3", "K2")}
    assert kb == {"SRC": 0.4, "K2": 1.0} and tb == {"ELK1": -0.5, "T9": 1.0}
    rep = io_mod.INPUT_REPORT
    assert rep["ms"]["missing_values_dropped"] == 1
    assert rep["kinase_alpha"]["without_alpha"] == 2  # S_2 <- SRC, T_3 <- K2
    assert rep["tfopt"]["tf_level_beta_source"] == {"protein": 1, "mrna": 1}
    assert "sign" not in tf.columns  # tf_sign_source "beta" (legacy): no sign column


def test_missing_alpha_policy_one_row_mean_drop(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    paths = _inputs(tmp_path)
    kin, tf, *_ = io_mod.load_data(_args(paths))
    a = {(r.protein, r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("EGFR", "S_2", "SRC")] == 1.0 and a[("EGFR", "Y_1068", "SRC")] == 0.75
    assert dict(zip(tf["tf"] + tf["target"], tf["alpha"]))["T9EGFR"] == 1.0

    kin, tf, *_ = io_mod.load_data(_args(paths, missing_alpha_policy="row_mean"))
    a = {(r.protein, r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("EGFR", "S_2", "SRC")] == 1.0  # its row (EGFR S_2) has no covered edge: kept at 1.0, counted
    assert io_mod.INPUT_REPORT["kinase_alpha"]["edges_kept_at_one"] == 2
    t = dict(zip(tf["tf"] + tf["target"], tf["alpha"]))
    assert t["T9EGFR"] == pytest.approx(0.5)  # mean of EGFR's covered TF edges (ELK1 0.5)

    kin, tf, *_ = io_mod.load_data(_args(paths, missing_alpha_policy="drop"))
    assert len(kin) == 2 and set(tf["tf"] + tf["target"]) == {"ELK1EGFR", "ELK1B"}

    with pytest.raises(ValueError, match="missing_alpha_policy"):
        io_mod.load_data(_args(paths, missing_alpha_policy="zero"))


def test_absent_workbooks_give_alpha_one_and_no_priors(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    kin, tf, *_, kb, tb = io_mod.load_data(_args(_inputs(tmp_path, kinopt=False, tfopt=False),
                                                 missing_alpha_policy="drop"))
    assert (kin["alpha"] == 1.0).all() and (tf["alpha"] == 1.0).all() and kb == {} and tb == {}
    assert [p["status"] for p in io_mod.EXTERNAL_RESULTS_PROVENANCE] == ["absent", "absent"]


def test_surplus_time_columns_are_an_error(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    with pytest.raises(io_mod.InputError, match="time columns"):
        io_mod.load_data(_args(_inputs(tmp_path, ms_extra_col=True)))


def test_empty_identifier_cells_are_dropped_and_counted(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    paths = _inputs(tmp_path, kin_rows={"GeneID": ["A", None, "C"], "Psite": ["S_1", "S_2", "S_3"],
                                        "Kinase": ["{K1}", "{K1}", None]},
                    tf_rows={"Source": ["T1", None], "Target": ["A", "B"]})
    kin, tf, *_ = io_mod.load_data(_args(paths))
    assert list(kin["protein"]) == ["A"] and "NAN" not in set(kin["kinase"])
    assert io_mod.INPUT_REPORT["kinase_network"]["rows_with_empty_cell_dropped"] == 2
    assert io_mod.INPUT_REPORT["tf_network"]["rows_with_empty_cell_dropped"] == 1


def _collectri(tmp_path, rows):
    p = tmp_path / "collectri.csv"
    pd.DataFrame(rows, columns=["source_genesymbol", "target_genesymbol", "is_stimulation",
                                "is_inhibition"]).to_csv(p, index=False)
    return str(p)


def test_collectri_signs_and_conflicts(tmp_path):
    from phoskintime.networkmodel.io import read_collectri_signs

    path = _collectri(tmp_path, [("elk1", "EGFR", 1, 0), ("ELK1", "B", 0, 1), ("X", "Y", 1, 0), ("X", "Y", 0, 1),
                                 ("Z", "W", 0, 0)])
    rep = {}
    signs = read_collectri_signs(path, rep)
    assert signs == {("ELK1", "EGFR"): 1, ("ELK1", "B"): -1}
    assert rep["pairs_without_sign"] == 2 and len(rep["sha256"]) == 64


@pytest.mark.parametrize("missing", ["activating", "drop", "error"])
def test_tf_sign_source_network(tmp_path, missing):
    import phoskintime.networkmodel.io as io_mod

    paths = _inputs(tmp_path)
    col = _collectri(tmp_path, [("ELK1", "EGFR", 1, 0), ("ELK1", "B", 0, 1)])  # T9 -> EGFR has no sign
    args = _args(paths, tf_sign_source="network", tf_sign_policy_missing=missing, collectri=col)
    if missing == "error":
        with pytest.raises(io_mod.InputError, match="no CollecTRI sign"):
            io_mod.load_data(args)
        return
    _, tf, *_, tb = io_mod.load_data(args)
    s = dict(zip(tf["tf"] + tf["target"], tf["sign"]))
    assert s["ELK1EGFR"] == 1.0 and s["ELK1B"] == -1.0
    assert ("T9EGFR" in s) == (missing == "activating")
    assert io_mod.EXTERNAL_RESULTS_PROVENANCE[-1]["tool"] == "CollecTRI"


def test_tf_edge_weight_rules():
    from phoskintime.networkmodel.BuildMatrix import tf_edge_weights

    df = pd.DataFrame({"tf": ["A", "B"], "target": ["X", "X"], "alpha": [0.5, 0.25]})
    beta = {"A": -2.0}
    assert tf_edge_weights(df, beta).tolist() == [-1.0, 0.25]  # legacy: alpha * beta
    assert tf_edge_weights(df.assign(sign=[1.0, -1.0]), beta).tolist() == [1.0, -0.25]  # sign * alpha * |beta|
    assert tf_edge_weights(df.assign(sign=1.0), beta).tolist() == [1.0, 0.25]  # "none"


def _kinopt_run(tmp_path, alpha, beta, fun, accepted):
    run = tmp_path / "kinopt_run" / "General"
    run.mkdir(parents=True)
    params = np.array([list(a) + list(b) for a, b in zip(alpha, beta)], dtype=float)
    np.savez(run / "multistart_params.npz", params=params, fun=np.array(fun), seed=np.arange(len(fun)) + 7,
             start_id=np.arange(len(fun)))
    order = np.argsort(fun, kind="stable")
    rank = np.empty(len(fun), int)
    rank[order] = np.arange(1, len(fun) + 1)
    pd.DataFrame({"rank": rank, "start_id": np.arange(len(fun)), "fun": fun, "accepted": accepted}).sort_values(
        "rank").to_csv(run / "multistart_summary.csv", index=False)
    return str(run.parent)


def test_kinopt_per_start_ensemble(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    paths = _inputs(tmp_path)
    # workbook = start 1 (α 0.75/0.25, β 0.4/0.6/1.0), the best accepted start
    run = _kinopt_run(tmp_path, alpha=[(0.5, 0.5), (0.75, 0.25), (1.0, 0.0), (0.0, 1.0)],
                      beta=[(0.5, 0.5, 1.0), (0.4, 0.6, 1.0), (0.2, 0.8, 1.0), (0.4, 0.6, 1.0)],
                      fun=[1.005, 1.0, 1.009, 1.001], accepted=[True, True, True, False])
    kin, *_, kb, _ = io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_mean", kinopt_run_dir=run,
                                            kinopt_ensemble_tol=0.006))
    a = {(r.psite, r.kinase): r.alpha for r in kin.itertuples()}
    assert a[("Y_1068", "SRC")] == pytest.approx((0.5 + 0.75) / 2)  # starts 0 and 1 (3 too far, 3 not accepted)
    assert kb["SRC"] == pytest.approx(0.45)
    assert io_mod.INPUT_REPORT["kinopt"]["per_start"]["members"] == [0, 1]

    kin, *_ = io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_member", kinopt_run_dir=run,
                                     kinopt_ensemble_member=2))
    assert {(r.psite, r.kinase): r.alpha for r in kin.itertuples()}[("Y_1068", "SRC")] == 1.0


def test_kinopt_run_folder_must_belong_to_the_workbook(tmp_path):
    import phoskintime.networkmodel.io as io_mod

    paths = _inputs(tmp_path)
    run = _kinopt_run(tmp_path, alpha=[(0.6, 0.4)], beta=[(0.4, 0.6, 1.0)], fun=[1.0], accepted=[True])
    with pytest.raises(io_mod.InputError, match="does not belong to the workbook"):
        io_mod.load_data(_args(paths, kinopt_alpha_source="ensemble_mean", kinopt_run_dir=run))
