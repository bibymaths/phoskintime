"""Time-resolved export of every networkmodel quantity, at the knot times and on a continuous grid
(TIME_RESOLVED_EXPORT.md).

Principle: every exported quantity is computed by the SAME functions the RHS evaluates, at the requested times;
nothing is re-interpolated.
- constants: their fitted value (broadcast to every time point for convenience);
- K_raw, Kt, S, TF inputs, synthesis: the rules of the run's SBML model (``networkmodel.simulate_sbml``: the drive as
  PCHIP + drive_extrapolation, exact at any t), reported by roadrunner at the requested times;
- state-dependent quantities: from one solve of the SBML model at those times (roadrunner, the run's tolerances), and
  dy/dt from the model's right-hand side at (t, y(t)).
S or any state-dependent quantity is never PCHIP- or linearly interpolated from values at the knots or observation
times (PCHIP is nonlinear: PCHIP(sum W c_k K) != sum W c_k PCHIP(K)).

Two time sets, one evaluation: KNOTS (the kinase knots plus every modality's observation times, each labelled) and
CONTINUOUS (n_log log-spaced + n_lin linear points + all KNOTS times, from t0 to t_end). Both are slices of one solve
over their union, with the rules reported at every time.

The model is rebuilt from a finished run folder (its network exports, fitted parameters, metadata.json effective
settings and diagnostics/dense_trajectories.csv); the rebuild is accepted only if it reproduces the run's saved dense
trajectories. Entry points: ``python -m networkmodel.time_resolved --run-dir <dir> [--t-end T] [--export-fluxes]``
(pixi task ``time-resolved``) and the runner flag ``--export-time-resolved``.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

logger = logging.getLogger("networkmodel.time_resolved")

N_LOG = 400
N_LIN = 600
MAX_FLUX_STATES = 64  # model 2: per-state fluxes only for proteins with <= 64 states
REBUILD_TOL = 1e-10  # max |y_rebuild - y_saved| / max(|y_saved|) on the run's dense grid
# Owner decision Q0 (DECISIONS_M2): the exported states come from one solve over the union of both time sets, so they
# agree with the fit's own solve to solver accuracy, not bit for bit; accepted bound (B4-B7 measured <= 1.7e-7).
FIT_AGREEMENT_ABS = 2e-7
MODEL_NAMES = {0: "distributive", 1: "sequential", 2: "combinatorial", 4: "saturation"}
PARAM_ORDER = ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale")


@dataclass
class RebuiltRun:
    """Everything the RHS needs, rebuilt from a finished run folder.

    Attributes:
        run_dir (Path): The run folder.
        sys (SimpleNamespace): Minimal system (``idx``, ``W_global``, ``tf_mat``, ``tf_deg``, ``kin``).
        model_id (int): Model code (``MODEL_NAMES``).
        params (dict): Fitted physical parameters per group (``PARAM_ORDER``).
        y0 (np.ndarray): Initial state (first row of the dense trajectories).
        state_names (list): State column names of dense_trajectories.csv.
        site_labels (list): ``(protein, psite)`` in W / S row order.
        solver (dict): The run's solver tolerances (``rtol``, ``atol``, ``max_steps`` of ``solver_fit``).
        drive_extrapolation (str): The run's drive_extrapolation.
        drive_tau (float): The run's drive_baseline_tau.
        obs_times (dict): Observation times per modality (``protein``, ``phospho``, ``rna``).
        status (pd.DataFrame | None): parameter_status.csv, if present.
        metadata (dict): The run's metadata.json.
        sbml (networkmodel.simulate_sbml.SbmlModel): The run's SBML model in roadrunner.
        rebuild_check (dict): Result of the check against the saved dense trajectories.
    """
    run_dir: Path
    sys: SimpleNamespace
    model_id: int
    params: dict
    y0: np.ndarray
    state_names: list
    site_labels: list  # [(protein, psite)] in W / S row order
    solver: dict
    drive_extrapolation: str
    drive_tau: float
    obs_times: dict
    status: pd.DataFrame | None
    metadata: dict
    sbml: object = None
    rebuild_check: dict = field(default_factory=dict)

    @property
    def idx(self):
        """The rebuilt network index (``sys.idx``)."""
        return self.sys.idx


REBUILD_FILES = ("metadata.json", "fitted_params_picked.json", "diagnostics/dense_trajectories.csv",
                 "S_rates_picked.csv", "network_kinase_inputs.csv", "network_W_global.csv", "network_tf_mat.csv",
                 "parameter_status.csv")


def _tree_dirty():
    """True/False if the code tree has uncommitted changes to tracked files; None if git is unavailable."""
    import subprocess

    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, check=True).stdout
    except Exception:
        return None
    return bool(out.strip())


def _read_csv(path: Path, what: str) -> pd.DataFrame:
    """Read a CSV of the run with an exact float64 round trip; FileNotFoundError naming ``what`` if it is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: the time-resolved rebuild needs the run's {what}.")
    return pd.read_csv(path, float_precision="round_trip")  # exact float64 round trip of the run's values


def rebuild_run(run_dir) -> RebuiltRun:
    """Rebuild the fitted model of a finished networkmodel run (no refit) and check it reproduces the run.

    Reads metadata.json (effective settings), diagnostics/dense_trajectories.csv (state layout and y0),
    S_rates_picked.csv (site order), network_kinase_inputs.csv (drive knots), network_W_global.csv, network_tf_mat.csv,
    fitted_params_picked.json and, if present, parameter_status.csv.

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        RebuiltRun: The rebuilt model, with ``rebuild_check`` filled.

    Raises:
        FileNotFoundError: metadata.json or a required CSV is missing.
        ValueError: The run used tf_orphan_policy "data_drive", lacks effective settings, has an unknown model code,
            or its files are inconsistent with each other.
    """
    import scipy.sparse as sp

    from networkmodel.kinase_drive import KinaseDrive
    from networkmodel.simulate_sbml import SbmlModel

    run = Path(run_dir)
    meta_path = run / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found: a rebuild needs the run's own metadata.json.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    eff = meta.get("effective_settings") or {}
    if eff.get("tf_orphan_policy") == "data_drive":
        raise ValueError(f"{meta_path}: the run used tf_orphan_policy 'data_drive'; the time-resolved rebuild does not "
                         "reconstruct the TF drive yet.")
    missing = [k for k in ("model_code", "solver_fit", "drive_extrapolation", "drive_baseline_tau",
                           "time_points_protein", "time_points_phospho", "time_points_rna") if k not in eff]
    if missing:
        raise ValueError(f"{meta_path} lacks effective settings {missing}; this run cannot be rebuilt.")
    model_id = int(eff["model_code"])
    if model_id not in MODEL_NAMES:
        raise ValueError(f"Unknown model_code {model_id} in {meta_path}.")

    dense = _read_csv(run / "diagnostics" / "dense_trajectories.csv", "diagnostics/dense_trajectories.csv")
    state_names = [c for c in dense.columns if c != "time"]
    proteins = list(dict.fromkeys(c.split(":", 1)[0] for c in state_names))
    widths = {p: sum(1 for c in state_names if c.split(":", 1)[0] == p) for p in proteins}

    s_df = _read_csv(run / "S_rates_picked.csv", "S_rates_picked.csv")
    site_labels = list(dict.fromkeys((str(r.protein), str(r.psite)) for r in s_df.itertuples(index=False)))
    sites = {p: [s for q, s in site_labels if q == p] for p in proteins}
    if [ps for p in proteins for ps in [(p, s) for s in sites[p]]] != site_labels:
        raise ValueError("S_rates_picked.csv sites are not ordered by the protein blocks of dense_trajectories.csv.")
    n_sites = np.asarray([len(sites[p]) for p in proteins], dtype=np.int32)
    n_states = (2 ** n_sites).astype(np.int32)
    expect_w = (1 + n_states) if model_id == 2 else (2 + n_sites)
    if [widths[p] for p in proteins] != [int(x) for x in expect_w]:
        raise ValueError(f"State layout of dense_trajectories.csv {widths} does not match model {model_id} with "
                         f"sites {dict(zip(proteins, n_sites.tolist()))}.")
    offset_y = np.concatenate([[0], np.cumsum(expect_w)[:-1]]).astype(np.int32)
    offset_s = np.concatenate([[0], np.cumsum(n_sites)[:-1]]).astype(np.int32)

    kin_df = pd.read_csv(run / "network_kinase_inputs.csv", index_col=0, float_precision="round_trip")
    kinases = [str(k) for k in kin_df.index]
    grid = np.asarray([float(str(c)[2:]) for c in kin_df.columns], dtype=np.float64)
    Kmat = kin_df.to_numpy(dtype=np.float64)

    p2i = {p: i for i, p in enumerate(proteins)}
    k2i = {k: i for i, k in enumerate(kinases)}
    row_of = {f"{p}_{s}": r for r, (p, s) in enumerate(site_labels)}
    w_df = _read_csv(run / "network_W_global.csv", "network_W_global.csv")
    unknown = sorted({str(x) for x in w_df["Site"]} - set(row_of)) + sorted({str(x) for x in w_df["Kinase"]} - set(k2i))
    if unknown:
        raise ValueError(f"network_W_global.csv names sites/kinases not in the run's layout: {unknown[:5]}")
    W = sp.csr_matrix((w_df["Weight"].to_numpy(dtype=np.float64),
                       ([row_of[str(x)] for x in w_df["Site"]], [k2i[str(x)] for x in w_df["Kinase"]])),
                      shape=(len(site_labels), len(kinases)))
    tf_df = _read_csv(run / "network_tf_mat.csv", "network_tf_mat.csv")
    if len(tf_df):
        tf = sp.csr_matrix((tf_df["Weight"].to_numpy(dtype=np.float64),
                            ([p2i[str(x)] for x in tf_df["Target"]], [p2i[str(x)] for x in tf_df["Source_TF"]])),
                           shape=(len(proteins), len(proteins)))
    else:
        tf = sp.csr_matrix((len(proteins), len(proteins)), dtype=np.float64)
    tf_deg = np.asarray(np.abs(tf).sum(axis=1)).ravel().astype(np.float64)  # as the runner computes it
    tf_deg[tf_deg < 1e-12] = 1.0

    idx = SimpleNamespace(N=len(proteins), proteins=proteins, kinases=kinases, p2i=p2i, k2i=k2i,
                          sites=[sites[p] for p in proteins], offset_y=offset_y, offset_s=offset_s, n_sites=n_sites,
                          n_states=n_states, state_dim=int(np.sum(expect_w)), proxy_map={})
    sys_ns = SimpleNamespace(idx=idx, W_global=W, tf_mat=tf, tf_deg=tf_deg, kin=SimpleNamespace(grid=grid, Kmat=Kmat))

    with open(run / "fitted_params_picked.json", encoding="utf-8") as fh:
        raw = json.load(fh)
    params = {k: np.asarray(raw[k], dtype=np.float64) for k in PARAM_ORDER}
    sizes = {"c_k": len(kinases), "A_i": idx.N, "B_i": idx.N, "C_i": idx.N, "D_i": idx.N, "E_i": idx.N,
             "Dp_i": len(site_labels), "tf_scale": 1}
    bad = {k: (params[k].size, n) for k, n in sizes.items() if params[k].size != n}
    if bad:
        raise ValueError(f"fitted_params_picked.json sizes do not match the layout: {bad}")

    if float(dense["time"].iloc[0]) != float(grid[0]):
        raise ValueError("dense_trajectories.csv does not start at the first kinase knot; y0 cannot be read from it.")
    y0 = dense[state_names].iloc[0].to_numpy(dtype=np.float64)
    for k in PARAM_ORDER:  # the fitted parameters on the namespace, as on a System (the SBML model reads them)
        setattr(sys_ns, k, params[k] if k != "tf_scale" else float(np.ravel(params[k])[0]))
    sys_ns.data_y0 = lambda: y0.copy()
    sys_ns.y0 = sys_ns.data_y0
    status_csv = run / "parameter_status.csv"
    status = pd.read_csv(status_csv, float_precision="round_trip") if status_csv.is_file() else None

    drive = KinaseDrive(grid, Kmat, extrapolation=str(eff["drive_extrapolation"]), tau=float(eff["drive_baseline_tau"]))
    rebuilt = RebuiltRun(
        run_dir=run, sys=sys_ns, model_id=model_id, params=params, y0=y0, state_names=state_names,
        site_labels=site_labels, solver={k: eff["solver_fit"][k] for k in ("rtol", "atol", "max_steps")},
        drive_extrapolation=drive.extrapolation, drive_tau=drive.tau,
        obs_times={"protein": [float(x) for x in eff["time_points_protein"]],
                   "phospho": [float(x) for x in eff["time_points_phospho"]],
                   "rna": [float(x) for x in eff["time_points_rna"]]},
        status=status, metadata=meta,
        sbml=SbmlModel(sys_ns, model_id, drive_extrapolation=drive.extrapolation, drive_baseline_tau=drive.tau),
    )
    rebuilt.rebuild_check = _check_rebuild(rebuilt, dense)
    return rebuilt


def _solve(model: RebuiltRun, times):
    """Solve the rebuilt SBML model from y0 at ``times`` with the run's tolerances; returns float64 states."""
    s = model.solver
    return model.sbml.simulate(model.sys, np.asarray(times, dtype=np.float64), rtol=float(s["rtol"]),
                               atol=float(s["atol"]), max_steps=int(s["max_steps"]), y0=model.y0)


def _check_rebuild(model: RebuiltRun, dense: pd.DataFrame) -> dict:
    """Check that the rebuilt model reproduces the run's saved dense trajectories (same grid, same solver config).

    Returns:
        dict: Reference, number of points, max scaled absolute difference, bit identity and tolerance.

    Raises:
        RuntimeError: The max scaled difference is not finite or exceeds ``REBUILD_TOL``.
    """
    saved = dense[model.state_names].to_numpy(dtype=np.float64)
    got = _solve(model, dense["time"].to_numpy(dtype=np.float64))
    scale = max(float(np.max(np.abs(saved))), 1e-300)
    err = float(np.max(np.abs(got - saved)) / scale)
    out = {"reference": "diagnostics/dense_trajectories.csv", "n_points": int(saved.shape[0]),
           "max_scaled_abs_diff": err, "bit_identical": bool(np.array_equal(got, saved)), "tolerance": REBUILD_TOL}
    if not np.isfinite(err) or err > REBUILD_TOL:
        raise RuntimeError(f"Time-resolved rebuild of {model.run_dir} does not reproduce the run's dense trajectories "
                           f"(max scaled diff {err:.3e} > {REBUILD_TOL:g}); not exporting.")
    return out


def time_sets(knots, obs_times: dict, t_end=None, n_log: int = N_LOG, n_lin: int = N_LIN):
    """Return the KNOTS (times, labels) and CONTINUOUS times.

    Labels: 'knot' and 'obs_<modality>', joined with ';'. CONTINUOUS holds ``n_lin`` linear points from the first KNOTS
    time to ``t_end``, ``n_log`` log-spaced points from the first positive knot to ``t_end``, and every KNOTS time up
    to ``t_end``.

    Args:
        knots (array-like): Kinase drive knots.
        obs_times (dict): Observation times per modality.
        t_end (float | None): End of the continuous grid (default: last knot).
        n_log (int): Log-spaced points.
        n_lin (int): Linear points.

    Returns:
        tuple: (k_times, k_labels, c_times, t_end).

    Raises:
        ValueError: ``t_end`` is not after the first time point.
    """
    knots = np.asarray(knots, dtype=np.float64)
    labels: dict[float, list[str]] = {float(t): ["knot"] for t in knots}
    for mod in ("protein", "phospho", "rna"):
        for t in obs_times.get(mod, []):
            labels.setdefault(float(t), []).append(f"obs_{mod}")
    k_times = np.asarray(sorted(labels), dtype=np.float64)
    k_labels = [";".join(labels[float(t)]) for t in k_times]
    t0 = float(k_times[0])
    t_end = float(knots[-1]) if t_end is None else float(t_end)
    if not t_end > t0:
        raise ValueError(f"t_end ({t_end}) must be after the first time point ({t0}).")
    pos = knots[knots > 0.0]
    t_first = float(pos[0]) if pos.size else t_end
    parts = [np.linspace(t0, t_end, int(n_lin)), k_times[k_times <= t_end]]
    if t_first < t_end:
        parts.append(np.geomspace(t_first, t_end, int(n_log)))
    c_times = np.unique(np.concatenate(parts))
    c_times = c_times[(c_times >= t0) & (c_times <= t_end)]
    return k_times, k_labels, c_times, t_end


def evaluate(model: RebuiltRun, times) -> dict:
    """Run one solve of the SBML model at ``times`` (strictly increasing) with its rules reported, and dy/dt at every
    (t, y(t)).

    Logs a warning if ``times`` extend past the last kinase knot.

    Args:
        model (RebuiltRun): The rebuilt model.
        times (array-like): Strictly increasing times.

    Returns:
        dict: ``K_raw``, ``Kt``, ``S_all``, ``P_vec``, ``TF_inputs``, ``synth`` (the model's rules) plus
            ``time``, ``y`` and ``dydt``, as float64 arrays.
    """
    from networkmodel.exchange.sbml import sid

    times = np.asarray(times, dtype=np.float64)
    last = float(np.asarray(model.sys.kin.grid, dtype=float)[-1])
    if float(times[-1]) > last:
        policy = model.drive_extrapolation + (f" (tau = {model.drive_tau:g} min)"
                                              if model.drive_extrapolation == "baseline" else "")
        logger.warning("[Drive] Exporting to t = %g min, past the last kinase knot (%g min): the run's "
                       "drive_extrapolation = %s.", float(times[-1]), last, policy)
    idx, sm, s = model.idx, model.sbml, model.solver
    genes, kinases = list(map(str, idx.proteins)), list(map(str, idx.kinases))
    groups = {"K_raw": [sid("K", k) for k in kinases], "Kt": [sid("Kt", k) for k in kinases],
              "S_all": [sid("S", g, str(site)) for i, g in enumerate(genes) for site in idx.sites[i]],
              "TF_inputs": [sid("TFinput", g) for g in genes], "synth": [sid("synth", g) for g in genes],
              "Ptotal": [sid("Ptotal", g) for g in genes]}
    rr = sm.rr
    rr.reset()
    sm.set_parameters(model.sys)
    rr.integrator.relative_tolerance = float(s["rtol"])
    rr.integrator.absolute_tolerance = float(s["atol"])
    rr.integrator.maximum_num_steps = int(s["max_steps"])
    rr.model.setTime(float(times[0]))
    sm._set_state(model.y0)
    extra = [x for ids in groups.values() for x in ids]
    rr.timeCourseSelections = ["time"] + sm.state_map + extra
    res = np.asarray(rr.simulate(times=[float(x) for x in times]), dtype=np.float64)
    Y = res[:, 1:1 + len(sm.state_map)]
    out, col = {}, 1 + len(sm.state_map)
    for name, ids in groups.items():
        out[name] = res[:, col:col + len(ids)]
        col += len(ids)
    # the driver activity of every protein in the TF input, as the backend chooses it: a kinase proxy's Kt, else the
    # protein's total
    k2i = {k: j for j, k in enumerate(kinases)}
    proxies = dict(getattr(idx, "proxy_map", {}) or {})
    P_vec = out["Ptotal"].copy()
    for i, g in enumerate(genes):
        kp = g if g in k2i else proxies.get(g)
        if kp in k2i:
            P_vec[:, i] = out["Kt"][:, k2i[kp]]
    out["P_vec"] = P_vec
    del out["Ptotal"]
    dydt = np.stack([sm.rates(model.sys, float(t_), y) for t_, y in zip(times, Y)])
    out.update(time=times, y=Y, dydt=dydt)
    return out


def fluxes(model: RebuiltRun, ev: dict) -> pd.DataFrame:
    """Return per-transition fluxes as the RHS forms them.

    Long table: time, flux, protein, site, from_state, to_state, value. '' as from_state = a source, '' as to_state = a
    sink. Model 2: only proteins with <= 64 states.

    Args:
        model (RebuiltRun): The rebuilt model.
        ev (dict): Output of `evaluate`.

    Returns:
        pd.DataFrame: The flux table.
    """
    idx, p, m = model.idx, model.params, model.model_id
    Y, S, synth, T = ev["y"], ev["S_all"], ev["synth"], ev["time"]
    rows = []

    def add(kind, prot, site, src, dst, val):
        rows.append(pd.DataFrame({"time": T, "flux": kind, "protein": prot, "site": site, "from_state": src,
                                  "to_state": dst, "value": np.asarray(val, dtype=np.float64)}))

    for i, prot in enumerate(idx.proteins):
        off, s_off, ns = int(idx.offset_y[i]), int(idx.offset_s[i]), int(idx.n_sites[i])
        nm = lambda k: f"{prot}:state{k}"  # noqa: E731
        R = Y[:, off]
        Ai, Bi, Ci, Di, Ei = (float(p[k][i]) for k in ("A_i", "B_i", "C_i", "D_i", "E_i"))
        add("mrna_synthesis", prot, "", "", f"{prot}:R", synth[:, i])
        add("mrna_decay", prot, "", f"{prot}:R", "", Bi * R)
        if m == 2:
            nst = int(idx.n_states[i])
            if nst > MAX_FLUX_STATES:
                logger.info("[TimeResolved] fluxes skipped for %s: %d states > %d", prot, nst, MAX_FLUX_STATES)
                continue
            P = Y[:, off + 1: off + 1 + nst]
            add("translation", prot, "", "", nm(0), Ci * R)
            for st in range(nst):
                add("decay_D", prot, "", nm(st), "", Di * P[:, st])
            for j in range(ns):
                bit, site = 1 << j, idx.sites[i][j]
                for st in range(nst):
                    if st & bit:
                        add("dephosphorylation", prot, site, nm(st), nm(st ^ bit), Ei * P[:, st])
                        add("decay_Dp", prot, site, nm(st), "", float(p["Dp_i"][s_off + j]) * P[:, st])
                    else:
                        add("phosphorylation", prot, site, nm(st), nm(st | bit), S[:, s_off + j] * P[:, st])
        elif m == 1:
            add("translation", prot, "", "", nm(0), Ci * R)
            add("decay_D", prot, "", nm(0), "", Di * Y[:, off + 1])
            for j in range(ns):
                site, Pj = idx.sites[i][j], Y[:, off + 2 + j]
                add("phosphorylation", prot, site, nm(j), nm(j + 1), S[:, s_off + j] * Y[:, off + 1 + j])
                add("dephosphorylation", prot, site, nm(j + 1), nm(j), Ei * Pj)
                add("decay_Dp", prot, site, nm(j + 1), "", float(p["Dp_i"][s_off + j]) * Pj)
                add("decay_D", prot, site, nm(j + 1), "", Di * Pj)
        else:
            P = Y[:, off + 1]
            add("translation", prot, "", "", nm(0), (Ci * R) / (1.0 + R) if m == 4 else Ci * R)
            add("decay_D", prot, "", nm(0), "", Di * P)
            for j in range(ns):
                site, yj = idx.sites[i][j], Y[:, off + 2 + j]
                fwd = (S[:, s_off + j] * P) / (1.0 + P) if m == 4 else S[:, s_off + j] * P
                add("phosphorylation", prot, site, nm(0), nm(1 + j), fwd)
                add("dephosphorylation", prot, site, nm(1 + j), nm(0), Ei * yj)
                add("decay_Dp", prot, site, nm(1 + j), "", float(p["Dp_i"][s_off + j]) * yj)
                add("decay_D", prot, site, nm(1 + j), "", Di * yj)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["time", "flux", "protein", "site", "from_state", "to_state", "value"])


def dydt_from_fluxes(state_names, flux_df: pd.DataFrame, times) -> np.ndarray:
    """Return the sum of inflows minus outflows per state (a check that the fluxes are complete).

    Args:
        state_names (list): State names, in column order.
        flux_df (pd.DataFrame): Output of `fluxes`.
        times (array-like): The times of ``flux_df``.

    Returns:
        np.ndarray: Shape (n_times, n_states).
    """
    pos = {n: k for k, n in enumerate(state_names)}
    t_index = {float(t): k for k, t in enumerate(np.asarray(times, dtype=np.float64))}
    dy = np.zeros((len(t_index), len(state_names)))
    ti = np.asarray([t_index[float(t)] for t in flux_df["time"]])
    v = flux_df["value"].to_numpy(dtype=np.float64)
    for col, sign in (("to_state", 1.0), ("from_state", -1.0)):
        names = flux_df[col].to_numpy()
        mask = names != ""
        np.add.at(dy, (ti[mask], np.asarray([pos[n] for n in names[mask]], dtype=int)), sign * v[mask])
    return dy


def _raw_of(v):
    """Return the raw coordinate of physical value(s) ``v``: ln in log mode, ``ln(expm1(v))`` in softplus mode."""
    from networkmodel import parameterisation as P

    return np.log(v) if P.is_log() else np.log(np.expm1(v))


def _constants(model: RebuiltRun) -> pd.DataFrame:
    """Return the fitted constants (parameter, group, entity, value, raw_value).

    Columns of parameter_status.csv are joined when the run has them.
    """
    idx = model.idx
    rows = []
    ent = {"c_k": idx.kinases, "A_i": idx.proteins, "B_i": idx.proteins, "C_i": idx.proteins, "D_i": idx.proteins,
           "E_i": idx.proteins, "Dp_i": [f"{p}_{s}" for p, s in model.site_labels], "tf_scale": [""]}
    for g in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"):
        vals = np.ravel(model.params[g])
        for e, v in zip(ent[g], vals):
            rows.append({"parameter": g if g == "tf_scale" else f"{g}[{e}]", "group": g, "entity": e,
                         "value": float(v), "raw_value": float(_raw_of(v)) if v > 0 else float("nan")})
    df = pd.DataFrame(rows)
    if model.status is not None:
        keep = [c for c in ("parameter", "lower", "upper", "status", "label", "identifiability", "is_estimate")
                if c in model.status.columns]
        df = df.merge(model.status[keep], on="parameter", how="left")
    return df


def _set_tables(model: RebuiltRun, ev: dict, sel: np.ndarray, extra: dict) -> dict:
    """Return the wide tables of one time set (kinase_drive, S_sites, driver_activity, tf_input, effective_synthesis,
    states, dydt), each with time, ``extra`` columns and an ``extrapolated`` flag.
    """
    idx = model.idx
    t = ev["time"][sel]
    ext = t > float(model.sys.kin.grid[-1])
    base = {"time": t, **{k: np.asarray(v) for k, v in extra.items()}, "extrapolated": ext}

    def frame(values, cols):
        return pd.DataFrame({**base, **{c: values[:, k] for k, c in enumerate(cols)}})

    site_cols = [f"{p}_{s}" for p, s in model.site_labels]
    drive = np.concatenate([ev["K_raw"][sel], ev["Kt"][sel]], axis=1)
    return {
        "kinase_drive": frame(drive, [f"K_raw:{k}" for k in idx.kinases] + [f"Kt:{k}" for k in idx.kinases]),
        "S_sites": frame(ev["S_all"][sel], site_cols),
        "driver_activity": frame(ev["P_vec"][sel], list(idx.proteins)),
        "tf_input": frame(ev["TF_inputs"][sel], list(idx.proteins)),
        "effective_synthesis": frame(ev["synth"][sel], list(idx.proteins)),
        "states": frame(ev["y"][sel], model.state_names),
        "dydt": frame(ev["dydt"][sel], model.state_names),
    }


LONG_QUANTITIES = (("K_raw", "kinases"), ("Kt", "kinases"), ("S_all", "sites"), ("P_vec", "proteins"),
                   ("TF_inputs", "proteins"), ("synth", "proteins"), ("y", "states"), ("dydt", "states"))
LONG_NAMES = {"S_all": "S", "P_vec": "driver_activity", "TF_inputs": "tf_input", "synth": "effective_synthesis",
              "y": "state"}


def _long(model: RebuiltRun, ev: dict, sets: dict, consts: pd.DataFrame) -> pd.DataFrame:
    """Return the long table of every quantity and constant over both time sets.

    Columns: time, time_set, quantity, entity, value, extrapolated.
    """
    names = {"kinases": list(model.idx.kinases), "sites": [f"{p}_{s}" for p, s in model.site_labels],
             "proteins": list(model.idx.proteins), "states": list(model.state_names)}
    last = float(model.sys.kin.grid[-1])
    parts = []
    for set_name, sel in sets.items():
        t = ev["time"][sel]
        for key, kind in LONG_QUANTITIES:
            vals = ev[key][sel]
            ents = names[kind]
            parts.append(pd.DataFrame({"time": np.repeat(t, len(ents)), "time_set": set_name,
                                       "quantity": LONG_NAMES.get(key, key), "entity": np.tile(ents, t.size),
                                       "value": vals.reshape(-1), "extrapolated": np.repeat(t > last, len(ents))}))
        parts.append(pd.DataFrame({"time": np.repeat(t, len(consts)), "time_set": set_name, "quantity": "constant",
                                   "entity": np.tile(consts["parameter"].to_numpy(), t.size),
                                   "value": np.tile(consts["value"].to_numpy(), t.size),
                                   "extrapolated": np.repeat(t > last, len(consts))}))
    return pd.concat(parts, ignore_index=True)


def export_time_resolved(run_dir, out_dir=None, t_end=None, export_fluxes: bool = False,
                         n_log: int = N_LOG, n_lin: int = N_LIN) -> Path:
    """Rebuild the run in ``run_dir`` (no refit) and write ``<run_dir>/time_resolved/`` (or ``out_dir``).

    Args:
        run_dir (str | Path): The run folder.
        out_dir (str | Path | None): Output folder.
        t_end (float | None): End of the continuous grid (default: last knot).
        export_fluxes (bool): Also write per-transition fluxes.
        n_log (int): Log-spaced points of the continuous grid.
        n_lin (int): Linear points of the continuous grid.

    Returns:
        Path: The output folder.
    """
    model = rebuild_run(run_dir)
    out = Path(out_dir) if out_dir is not None else Path(run_dir) / "time_resolved"
    return export_model(model, out, t_end=t_end, export_fluxes=export_fluxes, n_log=n_log, n_lin=n_lin)


def export_model(model: RebuiltRun, out, t_end=None, export_fluxes: bool = False,
                 n_log: int = N_LOG, n_lin: int = N_LIN) -> Path:
    """Evaluate ``model`` on both time sets (one solve over their union) and write the time_resolved/ layout.

    Writes ``knots/`` and ``continuous/`` (wide CSV tables, optional fluxes.csv), constants.csv, long.parquet (or
    long.csv if parquet cannot be written), time_resolved.npz and metadata.json; earlier outputs are removed first.

    Args:
        model (RebuiltRun): The rebuilt model.
        out (str | Path): Output folder.
        t_end (float | None): End of the continuous grid (default: last knot).
        export_fluxes (bool): Also write per-transition fluxes.
        n_log (int): Log-spaced points of the continuous grid.
        n_lin (int): Linear points of the continuous grid.

    Returns:
        Path: The output folder.
    """
    from common.results import file_sha256, git_commit, to_json_safe

    out = Path(out)
    import shutil

    for name in ("knots", "continuous"):
        if (out / name).is_dir():
            shutil.rmtree(out / name)
    for name in ("constants.csv", "long.parquet", "long.csv", "time_resolved.npz", "metadata.json"):
        (out / name).unlink(missing_ok=True)
    k_times, k_labels, c_times, t_end = time_sets(model.sys.kin.grid, model.obs_times, t_end, n_log, n_lin)
    union = np.unique(np.concatenate([k_times, c_times]))
    ev = evaluate(model, union)
    pos = {float(t): k for k, t in enumerate(union)}
    sets = {"knots": np.asarray([pos[float(t)] for t in k_times]),
            "continuous": np.asarray([pos[float(t)] for t in c_times])}
    consts = _constants(model)
    (out / "knots").mkdir(parents=True, exist_ok=True)
    (out / "continuous").mkdir(parents=True, exist_ok=True)
    consts.to_csv(out / "constants.csv", index=False)
    flux_all = fluxes(model, ev) if export_fluxes else None
    for set_name, sel in sets.items():
        extra = {"time_label": k_labels} if set_name == "knots" else {}
        for name, df in _set_tables(model, ev, sel, extra).items():
            df.to_csv(out / set_name / f"{name}.csv", index=False)
        if flux_all is not None:
            keep = flux_all["time"].isin(set(ev["time"][sel].tolist()))
            flux_all[keep].to_csv(out / set_name / "fluxes.csv", index=False)
    long = _long(model, ev, sets, consts)
    try:
        long.to_parquet(out / "long.parquet", index=False)
        long_file = "long.parquet"
    except (ImportError, ValueError):
        long.to_csv(out / "long.csv", index=False)
        long_file = "long.csv"
    npz = {"time": ev["time"], "knots_index": sets["knots"], "continuous_index": sets["continuous"],
           "constants": np.broadcast_to(consts["value"].to_numpy(), (union.size, len(consts))).copy(),
           "constant_names": np.asarray(consts["parameter"].tolist()),
           "kinases": np.asarray(model.idx.kinases), "proteins": np.asarray(model.idx.proteins),
           "sites": np.asarray([f"{p}_{s}" for p, s in model.site_labels]), "states": np.asarray(model.state_names)}
    for key, _ in LONG_QUANTITIES:
        npz[LONG_NAMES.get(key, key)] = ev[key]
    np.savez(out / "time_resolved.npz", **npz)
    last = float(model.sys.kin.grid[-1])
    meta = {
        "principle": "every quantity is the run's SBML model's own (its rules and right-hand side, reported by "
                     "roadrunner) at the requested times from one solve with the run's tolerances; nothing is "
                     "re-interpolated",
        "model_id": model.model_id, "model": MODEL_NAMES[model.model_id],
        "time_sets": {"knots": {"times": k_times.tolist(), "labels": k_labels},
                      "continuous": {"times": c_times.tolist(), "n_log": int(n_log), "n_lin": int(n_lin),
                                     "t_end": float(t_end)}},
        "last_knot": last, "n_extrapolated_points": int(np.sum(union > last)),
        "drive_extrapolation": model.drive_extrapolation, "drive_baseline_tau": model.drive_tau,
        "solver": {"solver": "roadrunner CVODE (the run's SBML model)", **dict(model.solver)},
        "commit": git_commit(), "commit_dirty": _tree_dirty(), "run_commit": model.metadata.get("git_commit"),
        "run_files_sha256": {f: file_sha256(Path(model.run_dir) / f) for f in REBUILD_FILES},
        "inputs": model.metadata.get("inputs"),
        "parameter_source": {"run_dir": str(Path(model.run_dir).resolve()), "file": "fitted_params_picked.json",
                             "sha256": file_sha256(Path(model.run_dir) / "fitted_params_picked.json")},
        "rebuild_check": model.rebuild_check, "fluxes": bool(export_fluxes), "long_file": long_file,
        "fit_agreement": f"agrees with the fit to solver accuracy (states at the observation times within "
                         f"{FIT_AGREEMENT_ABS:g} absolute of the fit's own solve; one combined solve)",
    }
    (out / "metadata.json").write_text(json.dumps(to_json_safe(meta), indent=2), encoding="utf-8")
    logger.info("[TimeResolved] wrote %s (%d knot-set times, %d continuous times)", out, k_times.size, c_times.size)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``python -m networkmodel.time_resolved``."""
    ap = argparse.ArgumentParser(prog="python -m networkmodel.time_resolved",
                                 description="Time-resolved export of a finished networkmodel run (no refit).")
    ap.add_argument("--run-dir", required=True, help="A finished networkmodel run folder (with metadata.json).")
    ap.add_argument("--t-end", type=float, default=None, help="End of the continuous grid (default: last knot).")
    ap.add_argument("--export-fluxes", action="store_true", help="Also write per-transition fluxes (fluxes.csv).")
    ap.add_argument("--out-dir", default=None, help="Output folder (default: <run-dir>/time_resolved).")
    return ap


def main(argv=None) -> int:
    """Command-line entry point: export a finished run and print the output folder.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv``).

    Returns:
        int: 0.
    """
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = export_time_resolved(a.run_dir, out_dir=a.out_dir, t_end=a.t_end, export_fluxes=a.export_fluxes)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
