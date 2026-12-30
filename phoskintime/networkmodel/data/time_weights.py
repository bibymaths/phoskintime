"""Time-resolved network weights (``[networkmodel] weights = "time_resolved"``; issue #125).

Input: a KinOpt or TFOpt run bundle of contract 1.3 (``tables/edge_weights_t.parquet`` and
``tables/regulator_weights_t.parquet`` beside the 1.2 tables, which hold the static solution). Each edge weight α(t)
and each TF's β(t) has one value per data time; between them they are linear in τ = ln(1 + t / t1), outside them the
end values are held, and the data times are the integrator's breakpoints:

- kinase site inflow: S_i(t) = Σ_k α_ik(t) · c_k · u_k(t);
- TF weight: w_gj(t) = α_gj(t) · β_j(t) (with tf_sign_source "network" / "none": sign · α_gj(t) · |β_j(t)|);
- the TF degree normalisation s stays the static one (Σ |w| of the static weights).

The static weights stay what the matrices ``W_global`` and ``tf_mat`` hold (bounds, degrees, diagnostics); only the
model's S and TF input read the weights over time. A network whose input has no time tables (a workbook or a 1.2
bundle) stays static. An edge the bundle does not cover keeps its static weight.

The bundle's ``smooth`` manifest block may name ``time_unit`` (default minutes), ``t1`` (default: the first positive
difference of the data times from the first one, with a warning) and ``interpolation`` (a bundle naming another rule is refused); a ``time_index`` column,
when present, joins the rows instead of the time labels.

Entry points: ``build`` (the run's weights), ``assignments`` (the SBML expressions), ``write_reports``,
``metadata_record``, ``matrix_at``.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.common.external_results import bundle_contract_for, is_absent, read_external_bundle
from phoskintime.config.logconf import setup_logger

logger = setup_logger(__name__)

#: built-in edge set -> (run input, the key columns of the bundle's edge table: target, site, regulator)
ROLES = {"site_kinases": ("kinopt", ("protein", "psite", "kinase")), "regulators": ("tfopt", ("mrna", "tf"))}
#: short names of the sets in SBML ids
SHORT = {"site_kinases": "kin", "regulators": "tf"}
#: minutes per unit of ``time_unit``
UNITS = {"min": 1.0, "minute": 1.0, "minutes": 1.0, "s": 1 / 60, "sec": 1 / 60, "second": 1 / 60, "seconds": 1 / 60,
         "h": 60.0, "hr": 60.0, "hour": 60.0, "hours": 60.0, "d": 1440.0, "day": 1440.0, "days": 1440.0}
#: spellings of the one interpolation rule PhosKinTime integrates (compared without case, spaces and punctuation)
INTERPOLATION_RULES = ("piecewise-linear in tau = ln(1 + t/t1), ends held",
                       "piecewise-linear in τ = ln(1 + t/t1), ends held",
                       "piecewise_linear_log1p", "piecewise-linear-log1p", "linear_tau")
#: a static weight of the model and the bundle's static weight agree to this (relative)
STATIC_RTOL = 1e-9


class TimeWeightError(ValueError):
    """A bundle or a setting that time-resolved weights cannot use."""


@dataclass
class Edge:
    """One weight of the model that changes over time (values at the set's ``times``)."""

    row: int
    col: int
    target: str
    site: str
    regulator: str
    static: float
    alpha: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    #: TF edges: β of the TF over time (None: 1.0) and the edge's sign (None: β's own, α·β)
    beta: np.ndarray | None = None
    sign: float | None = None
    #: the widest band max_t (alpha_hi - alpha_lo), and whether it exceeds the run's fraction
    width: float = 0.0
    resolved: bool = True
    #: kept at the static weight (its row has an unresolved edge and weights_unresolved = "static")
    held: bool = False

    def weight(self, x: np.ndarray, knots: np.ndarray) -> np.ndarray:
        """w at the τ values ``x`` (the static weight for a held edge)."""
        x = np.asarray(x, dtype=float)
        if self.held:
            return np.full(x.shape, self.static)
        a = np.interp(x, knots, self.alpha)
        if self.beta is None:
            return a if self.sign is None else self.sign * a
        b = np.interp(x, knots, self.beta)
        return a * b if self.sign is None else self.sign * a * np.abs(b)


@dataclass
class SetWeights:
    """The weights over time of one built-in edge set."""

    edge_set: str
    #: data times (min), strictly increasing, and the τ time scale (min)
    times: np.ndarray
    t1: float
    #: (row, column) of W_global / tf_mat -> Edge
    edges: dict = field(default_factory=dict)
    #: provenance of the bundle (metadata.json)
    record: dict = field(default_factory=dict)

    def tau(self, t) -> np.ndarray:
        return np.log1p(np.maximum(np.asarray(t, dtype=float), 0.0) / self.t1)

    @property
    def knots(self) -> np.ndarray:
        return self.tau(self.times)


@dataclass
class TimeWeights:
    """The run's weights over time (``System.time_weights``)."""

    sets: dict

    def breakpoints(self) -> list[float]:
        """Every time (min) where a weight's piece changes."""
        out: set[float] = set()
        for s in self.sets.values():
            out |= {float(t) for t in s.times}
            for e in s.edges.values():
                if e.sign is not None and e.beta is not None and not e.held:
                    out |= {float(math.expm1(k) * s.t1) for k in _crossings(s.knots, e.beta)}
        return sorted(out)


def matrix_at(sys_obj, edge_set: str, t: float):
    """``W_global`` / ``tf_mat`` of the System at time ``t``: the static matrix unless its weights change over time."""
    M = (sys_obj.W_global if edge_set == "site_kinases" else sys_obj.tf_mat).tocsr()
    tw = getattr(sys_obj, "time_weights", None)
    s = None if tw is None else tw.sets.get(edge_set)
    if s is None:
        return M
    M = M.tolil(copy=True)
    gone = (getattr(sys_obj, "removed_edges", None) or {}).get(edge_set, ())
    for (r, c), e in s.edges.items():
        if (r, c) not in gone:
            M[r, c] = float(e.weight(s.tau(t), s.knots))
    return M.tocsr()


def _crossings(knots: np.ndarray, values: np.ndarray) -> list[float]:
    """τ of the sign changes strictly between two knots."""
    out = []
    for i in range(len(values) - 1):
        a, b = float(values[i]), float(values[i + 1])
        if a * b < 0.0:
            out.append(float(knots[i] + (knots[i + 1] - knots[i]) * (a / (a - b))))
    return out


# --------------------------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _rule_key(text: str) -> str:
    return re.sub(r"[\s_\-.,;/()]+", "", str(text).lower())


def _time_axis(tables: dict, what: str):
    """(time labels in bundle units, {table: index of each row into them}); joined on ``time_index`` when both tables
    have it, else on the exact time labels."""
    by_index = all("time_index" in df.columns for df in tables.values())
    if by_index:
        pairs = pd.concat([df[["time_index", "time"]] for df in tables.values()]).drop_duplicates()
        if pairs["time_index"].duplicated().any():
            raise TimeWeightError(f"{what}: one time_index has several time labels")
        pairs = pairs.sort_values("time_index")
        labels = pairs["time"].to_numpy(float)
        pos = {int(i): n for n, i in enumerate(pairs["time_index"])}
        where = {k: np.array([pos[int(i)] for i in df["time_index"]], dtype=int) for k, df in tables.items()}
    else:
        labels = np.unique(np.concatenate([df["time"].to_numpy(float) for df in tables.values()]))
        pos = {float(v): n for n, v in enumerate(labels)}
        where = {k: np.array([pos[float(v)] for v in df["time"]], dtype=int) for k, df in tables.items()}
    if len(labels) < 2 or not np.all(np.isfinite(labels)) or np.any(np.diff(labels) <= 0) or labels[0] < 0:
        raise TimeWeightError(f"{what}: needs at least two data times, not negative and increasing with time_index; "
                              f"got {labels.tolist()}")
    return labels, where


def _series(df: pd.DataFrame, where: np.ndarray, keys: list[str], columns: list[str], n: int, what: str) -> dict:
    """key tuple -> array [len(columns), n]: exactly one row per key and time."""
    out: dict = {}
    seen: dict = {}
    values = df[columns].to_numpy(float)
    for r, key in enumerate(zip(*[df[k] for k in keys])):
        a = out.setdefault(key, np.full((len(columns), n), np.nan))
        m = int(where[r])
        if (key, m) in seen:
            raise TimeWeightError(f"{what}: {key} has two rows at one time")
        seen[(key, m)] = True
        a[:, m] = values[r]
    for key, a in out.items():
        if not np.all(np.isfinite(a)):
            raise TimeWeightError(f"{what}: {key} lacks a finite value at some data time")
    return out


def read_bundle(path, edge_set: str) -> dict | None:
    """The time tables of one bundle, or None when the input has none (no bundle, or contract 1.2).

    Returns:
        dict: times (min), t1 (min), alpha {key: [alpha, lo, hi]}, static {key: α}, beta {source: [β]}, static_beta
        {source: β}, record (provenance).

    Raises:
        TimeWeightError: One time table without the other, a member the manifest has no SHA-256 for, another
            interpolation rule, another time unit, or incomplete tables.
    """
    contract = None if is_absent(path) else bundle_contract_for(path)
    if contract is None:
        return None
    res = read_external_bundle(path, contract, ("edge_weights", "regulator_weights"),
                               optional=("edge_weights_t", "regulator_weights_t"))
    have = [n for n in ("edge_weights_t", "regulator_weights_t") if n in res.tables]
    what = f"{contract.tool} run bundle {res.path}"
    if not have:
        return None
    if len(have) != 2:
        raise TimeWeightError(f"{what}: has only tables/{have[0]}.parquet; contract 1.3 has both time tables")
    unverified = [n for n in (*have, "edge_weights", "regulator_weights")
                  if f"tables/{n}.parquet" not in res.verified]
    if unverified:
        raise TimeWeightError(f"{what}: manifest.json records no SHA-256 for {unverified}")

    smooth = res.manifest.get("smooth") or {}
    note = smooth.get("interpolation", res.manifest.get("interpolation"))
    if note is not None and _rule_key(note) not in {_rule_key(r) for r in INTERPOLATION_RULES}:
        raise TimeWeightError(f"{what}: interpolation {note!r}; PhosKinTime integrates only {INTERPOLATION_RULES[0]!r}")
    metric = smooth.get("metric")
    if metric not in (None, "log1p"):
        raise TimeWeightError(f"{what}: weight_time_metric {metric!r} is another interpolation rule; PhosKinTime "
                              f"integrates only {INTERPOLATION_RULES[0]!r}")
    unit = str(smooth.get("time_unit", res.manifest.get("time_unit", "min"))).strip().lower()
    if unit not in UNITS:
        raise TimeWeightError(f"{what}: unknown time_unit {unit!r}; known {sorted(UNITS)}")

    regulator = contract.tables["regulator_weights"][0]
    edge_keys = list(ROLES[edge_set][1])
    et, rt = res.tables["edge_weights_t"].copy(), res.tables["regulator_weights_t"].copy()
    ew, rw = res.tables["edge_weights"].copy(), res.tables["regulator_weights"].copy()
    for df in (et, ew):
        for k in edge_keys:
            df[k] = df[k].astype(str).str.strip() if k == "psite" else _norm(df[k])
    for df in (rt, rw):
        df[regulator] = _norm(df[regulator])
    level = lambda df: df[df["component"].isna() | (df["component"].astype(str).str.strip() == "")]  # noqa: E731
    labels, where = _time_axis({"edge": et, "regulator": rt}, what)
    times = labels * UNITS[unit]

    t1 = smooth.get("t1", res.manifest.get("t1"))
    if t1 is None:
        later = times[times > times[0]]  # ptmweight's rule: the smallest positive difference from the first time
        t1 = float(later[0] - times[0]) if later.size else 1.0
        logger.warning("[Weights] %s names no t1: τ = ln(1 + t/t1) with t1 = %g min, the first positive difference "
                       "of the data times from the first one", what, t1)
    else:
        t1 = float(t1) * UNITS[unit]
    if not (math.isfinite(t1) and t1 > 0):
        raise TimeWeightError(f"{what}: t1 must be > 0, got {t1!r}")

    alpha = _series(et, where["edge"], edge_keys, ["alpha", "alpha_lo", "alpha_hi"], len(times), what)
    mask = (rt["component"].isna() | (rt["component"].astype(str).str.strip() == "")).to_numpy()
    beta = _series(rt[mask], where["regulator"][mask], [regulator], ["beta"], len(times), what)
    static = {key: float(a) for key, a in zip(zip(*[ew[k] for k in edge_keys]), ew["alpha"])}
    lv = level(rw)
    static_beta = {str(k): float(v) for k, v in zip(lv[regulator], lv["beta"])}

    selected = smooth.get("selected") or {}
    record = {"tool": contract.tool, "path": str(res.path), "bundle_sha256": res.sha256,
              "bundle_schema": res.manifest.get("bundle_schema"), "tool_version": res.version,
              "lambda_alpha": selected.get("lambda_alpha"), "lambda_beta": selected.get("lambda_beta"),
              "lambda_hat_alpha": selected.get("lambda_hat_alpha"), "lambda_hat_beta": selected.get("lambda_hat_beta"),
              "selection_rule": smooth.get("select"), "penalty": smooth.get("variation"), "vary": smooth.get("vary"),
              "selected_point": selected.get("point"), "time_unit": unit, "t1_min": t1,
              "interpolation": INTERPOLATION_RULES[0], "times_min": [float(t) for t in times]}
    return {"times": times, "t1": t1, "alpha": alpha, "static": static,
            "beta": {k[0]: v[0] for k, v in beta.items()}, "static_beta": static_beta, "record": record}


# --------------------------------------------------------------------------------------------------------------------
# the run's weights
# --------------------------------------------------------------------------------------------------------------------
def refused_settings(opts: dict) -> None:
    """Settings that act on constant weights, refused by name (``TimeWeightError``)."""
    if float(opts.get("weight_smoothing_kin", 0) or 0) or float(opts.get("weight_smoothing_tf", 0) or 0) \
            or opts.get("weight_smoothing_estimate") or opts.get("weight_smoothing_kin_source", "fixed") != "fixed":
        raise TimeWeightError("weights = 'time_resolved' refuses weight_smoothing (weight_smoothing_kin, "
                              "weight_smoothing_tf, weight_smoothing_estimate, weight_smoothing_kin_source): it acts "
                              "on constant weights; the bundle's own smoothing over time replaces it.")
    if opts.get("kinopt_alpha_source", "workbook") != "workbook":
        raise TimeWeightError("weights = 'time_resolved' refuses kinopt_alpha_source other than 'workbook': it "
                              "replaces the static α with per-start values, which have no α(t).")


def build(args, idx, W_global, tf_mat, df_tf_model, mechanism, opts: dict, *, log=None) -> TimeWeights:
    """The weights over time of a run, from the run's bundles (``args.kinopt``, ``args.tfopt``).

    Args:
        args: The run's inputs.
        idx: The model index.
        W_global, tf_mat: The static matrices the run built.
        df_tf_model: The model's TF edges (with a ``sign`` column under tf_sign_source "network" / "none").
        mechanism: The run's mechanism (its assignments must not filter a set by the sign of a weight).
        opts (dict): The run's options.
        log: Logger.

    Returns:
        TimeWeights

    Raises:
        TimeWeightError: No bundle has time tables, a refused setting, a ``dirichlet`` edge set, or a static weight of
            the model that is not the bundle's.
    """
    log = log or logger
    refused_settings(opts)
    static_run = str(opts.get("weights_static_run", "") or "")
    if static_run and not (Path(static_run) / "model_spec" / "fit.json").is_file():
        raise TimeWeightError(f"weights_static_run = {static_run!r}: no model_spec/fit.json (a finished run)")
    from phoskintime.networkmodel.model import edges as _edges

    if _edges.estimated(mechanism):
        raise TimeWeightError("weights = 'time_resolved' refuses dirichlet (λ option 4: the mechanism file's [[edges]] "
                              f"{[e.id for e in _edges.estimated(mechanism)]} declare dirichlet): it refits constant "
                              "weights.")
    fraction, unresolved = float(opts["weights_band_fraction"]), str(opts["weights_unresolved"])
    sets = {}
    for edge_set, (role, keys) in ROLES.items():
        data = read_bundle(getattr(args, role, None), edge_set)
        if data is None:
            log.info("[Weights] %s: no time tables (%s); the static weights", edge_set, role)
            continue
        M = (W_global if edge_set == "site_kinases" else tf_mat).tocsr()
        sw = SetWeights(edge_set, data["times"], data["t1"], record=data["record"])
        signs = None
        if edge_set == "regulators" and df_tf_model is not None and "sign" in getattr(df_tf_model, "columns", ()):
            signs = {(str(t), str(f)): float(s) for t, f, s in
                     zip(df_tf_model["target"], df_tf_model["tf"], df_tf_model["sign"])}
        sites = None
        if edge_set == "site_kinases":
            sites = [(str(p), str(s)) for i, p in enumerate(idx.proteins) for s in idx.sites[i]]
        uncovered = []
        for r in range(M.shape[0]):
            row = M.getrow(r)
            for c, w in zip(row.indices, row.data):
                c = int(c)
                if edge_set == "site_kinases":
                    target, site = sites[r]
                    name = str(idx.kinases[c])
                    key, label = (target, site, name), (target, site, name)
                else:
                    target, name = str(idx.proteins[r]), str(idx.proteins[c])
                    key, label = (target, name), (target, "", name)
                if key not in data["alpha"]:
                    uncovered.append(key)
                    continue
                a, lo, hi = data["alpha"][key]
                beta = sign = None
                want = data["static"].get(key)
                if edge_set == "regulators":
                    beta = data["beta"].get(name)
                    sign = None if signs is None else signs[(target, name)]
                    b0 = data["static_beta"].get(name, 1.0)
                    if want is not None:
                        want = want * b0 if sign is None else sign * want * abs(b0)
                if want is None or not math.isclose(float(w), want, rel_tol=STATIC_RTOL, abs_tol=STATIC_RTOL):
                    raise TimeWeightError(f"{role}: the model's static weight of {key} is {float(w)!r}, the bundle's is "
                                          f"{want!r}: a setting changes this weight, so its values over time cannot be "
                                          "used (weights = 'static', or remove that setting)")
                width = float(np.max(hi - lo))
                sw.edges[(r, c)] = Edge(r, c, *label, static=float(w), alpha=a, lo=lo, hi=hi, beta=beta, sign=sign,
                                        width=width, resolved=width <= fraction)
        if unresolved == "static":  # a whole row: one edge held alone would break the row's sum of α
            rows = {e.row for e in sw.edges.values() if not e.resolved}
            for e in sw.edges.values():
                e.held = e.row in rows
        sw.record.update(edges=len(sw.edges), edges_without_values_over_time=len(uncovered),
                         unresolved_edges=sum(not e.resolved for e in sw.edges.values()),
                         edges_held_static=sum(e.held for e in sw.edges.values()),
                         band_fraction=fraction, unresolved_policy=unresolved)
        if uncovered:
            log.warning("[Weights] %s: %d edges have no α(t) in the bundle and keep their static weight: %s",
                        edge_set, len(uncovered), uncovered[:10])
        flips = sign_changes(sw)
        sw.record["beta_sign_changes"] = flips
        for name in flips:
            log.warning("[Weights] TF %s: β(t) changes sign within the run%s", name,
                        ", so it turns from activator to repressor or back partway through" if signs is None else
                        " (the edge signs come from the network, so only |β(t)| enters)")
        sets[edge_set] = sw
    if not sets:
        raise TimeWeightError("weights = 'time_resolved' needs a KinOpt or TFOpt run bundle of contract 1.3 (tables/"
                              "edge_weights_t.parquet, regulator_weights_t.parquet) as kinopt or tfopt")
    _refuse_sign_filters(mechanism, sets)
    return TimeWeights(sets)


def sign_changes(sw: SetWeights) -> list[str]:
    """The TFs whose β(t) is both positive and negative over the run."""
    return sorted({e.regulator for e in sw.edges.values()
                   if e.beta is not None and e.beta.min() < 0.0 < e.beta.max()})


def _refuse_sign_filters(mechanism, sets: dict) -> None:
    from phoskintime.networkmodel.model.assignments import DEFAULT, _scan, SETS

    known = {**SETS}
    for a in tuple(getattr(mechanism, "assignments", None) or DEFAULT):
        try:
            found = list(_scan(a.formula, {**known, **{k: ("", ()) for k in sets}}))
        except ValueError:  # a file's own edge set
            continue
        for *_, name, sign, _term in found:
            if sign is not None and name in sets:
                raise TimeWeightError(f"weights = 'time_resolved' refuses the sign filter of [[assignments]] {a.id} "
                                      f"(sum({name}[w {sign} 0], ...)): it reads the static weight's sign")


# --------------------------------------------------------------------------------------------------------------------
# SBML
# --------------------------------------------------------------------------------------------------------------------
def piecewise_tau(tau: str, knots, values, num) -> str:
    """The values at the τ knots as an SBML ``piecewise``: linear between them, the ends held."""
    k = [float(x) for x in knots]
    v = [float(x) for x in values]
    if all(x == v[0] for x in v):
        return num(v[0])
    terms = [num(v[0]), f"lt({tau}, {num(k[0])})"]
    for i in range(len(k) - 1):
        terms += [f"{num(v[i])} + {num(v[i + 1] - v[i])} * (({tau} - {num(k[i])}) / {num(k[i + 1] - k[i])})",
                  f"lt({tau}, {num(k[i + 1])})"]
    terms.append(num(v[-1]))
    return f"piecewise({', '.join(terms)})"


def assignments(plan, sys_obj, edge_set: str, add_param, add_assignment, sid, num) -> dict:
    """The weights over time of a set as SBML: τ, one parameter per α(t) (and β(t)) and the weight ids by (row,
    column), which the set's sums read in place of numbers. {} for a static set."""
    tw = getattr(sys_obj, "time_weights", None)
    sw = None if tw is None else tw.sets.get(edge_set)
    if sw is None:
        return {}
    short, knots = SHORT[edge_set], sw.knots
    tau = f"tau_w_{short}"

    def define(key: str, expr: str) -> str:
        add_param(key, None)
        plan.parameter_units[key] = "dimensionless"
        plan.dimensionless.add(key)
        add_assignment(key, expr)
        return key

    plan.weight_time[tau] = sw.t1
    define(tau, f"ln(1 + time / {num(sw.t1)})")
    out: dict = {}
    betas: dict = {}
    gone = (getattr(sys_obj, "removed_edges", None) or {}).get(edge_set, ())
    for (r, c), e in sw.edges.items():
        if e.held or (r, c) in gone:
            continue
        label = [e.target, e.site, e.regulator] if e.site else [e.target, e.regulator]
        alpha = piecewise_tau(tau, knots, e.alpha, num)
        if edge_set == "site_kinases":
            out[(r, c)] = define(sid(f"wt_{short}", *label), alpha)
            continue
        if e.beta is None:
            expr = alpha if e.sign is None else f"{num(e.sign)} * ({alpha})"
        else:
            if e.regulator not in betas:
                k, v = knots, e.beta
                if e.sign is not None:  # |β(t)|: a knot at each sign change keeps it linear between knots
                    cross = _crossings(knots, e.beta)
                    k = np.sort(np.concatenate([knots, cross]))
                    v = np.abs(np.interp(k, knots, e.beta))
                    v[np.isin(k, cross)] = 0.0
                betas[e.regulator] = define(sid("betat_tf", e.regulator), piecewise_tau(tau, k, v, num))
            a_id = define(sid("alphat_tf", *label), alpha)
            expr = f"{a_id} * {betas[e.regulator]}"
            if e.sign is not None:
                expr = f"{num(e.sign)} * {expr}"
        out[(r, c)] = define(sid(f"wt_{short}", *label), expr)
    plan.weight_knots = sorted(set(plan.weight_knots) | set(tw.breakpoints()))
    note = (f"Time-resolved weights ({edge_set}): {len(out)} edges, piecewise-linear in tau = ln(1 + time / "
            f"{sw.t1:g} min) between the data times, end values held; bundle sha256 {sw.record.get('bundle_sha256')}.")
    plan.notes.append(note)
    return out


# --------------------------------------------------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------------------------------------------------
REPORT_DIR = "time_resolved_weights"


def bands_table(tw: TimeWeights) -> pd.DataFrame:
    """One row per edge and data time: α(t) with ptmweight's multistart band, β(t), the weight and the static one."""
    rows = []
    for edge_set, sw in tw.sets.items():
        for e in sw.edges.values():
            w = e.weight(sw.knots, sw.knots)
            for m, t in enumerate(sw.times):
                rows.append({"edge_set": edge_set, "target": e.target, "site": e.site, "regulator": e.regulator,
                             "time_min": float(t), "alpha": e.alpha[m], "alpha_lo": e.lo[m], "alpha_hi": e.hi[m],
                             "beta": np.nan if e.beta is None else e.beta[m], "weight": w[m],
                             "static_weight": e.static, "resolved": e.resolved, "held_static": e.held})
    return pd.DataFrame(rows)


def resolved_table(tw: TimeWeights) -> pd.DataFrame:
    """The resolved-edge mask: the widest band of each edge over time and whether it is within the run's fraction."""
    return pd.DataFrame([{"edge_set": edge_set, "target": e.target, "site": e.site, "regulator": e.regulator,
                          "max_band_width": e.width, "resolved": e.resolved, "held_static": e.held}
                         for edge_set, sw in tw.sets.items() for e in sw.edges.values()])


def handover_table(tw: TimeWeights) -> pd.DataFrame:
    """The dominant kinase of each site over time. It changes only when another kinase's band lies wholly above the
    current dominant kinase's band (``alpha_lo`` > its ``alpha_hi``); ``leader`` is the largest α(t) as it is."""
    columns = ["protein", "site", "time_min", "dominant", "alpha", "alpha_lo", "alpha_hi", "leader", "changed"]
    sw = tw.sets.get("site_kinases")
    rows = []
    if sw is not None:
        by_row: dict = {}
        for e in sw.edges.values():
            by_row.setdefault(e.row, []).append(e)
        for r in sorted(by_row):
            edges = sorted(by_row[r], key=lambda e: e.regulator)
            current = None
            for m, t in enumerate(sw.times):
                leader = max(edges, key=lambda e: e.alpha[m])
                changed = current is not None and leader.lo[m] > current.hi[m]
                if current is None or changed:
                    current = leader
                rows.append({"protein": current.target, "site": current.site, "time_min": float(t),
                             "dominant": current.regulator, "alpha": current.alpha[m], "alpha_lo": current.lo[m],
                             "alpha_hi": current.hi[m], "leader": leader.regulator, "changed": changed})
    return pd.DataFrame(rows, columns=columns)


def drive_correction_table(tw: TimeWeights) -> pd.DataFrame:
    """Per kinase and time, α_ik(t) − α_ik(static) over the kinase's sites: a mean away from 0 with a small spread is
    the same change at all its sites, which reads as a correction of the kinase's drive u_k(t)."""
    columns = ["kinase", "time_min", "n_sites", "alpha_mean", "alpha_min", "alpha_max", "delta_mean", "delta_std"]
    sw = tw.sets.get("site_kinases")
    rows = []
    if sw is not None:
        by_kinase: dict = {}
        for e in sw.edges.values():
            by_kinase.setdefault(e.regulator, []).append(e)
        for k in sorted(by_kinase):
            a = np.array([e.alpha for e in by_kinase[k]])
            d = a - np.array([[e.static] for e in by_kinase[k]])
            for m, t in enumerate(sw.times):
                rows.append({"kinase": k, "time_min": float(t), "n_sites": len(a), "alpha_mean": a[:, m].mean(),
                             "alpha_min": a[:, m].min(), "alpha_max": a[:, m].max(), "delta_mean": d[:, m].mean(),
                             "delta_std": d[:, m].std()})
    return pd.DataFrame(rows, columns=columns)


def metadata_record(tw: TimeWeights) -> dict:
    """``metadata.json["network_weights"]``: the provenance of each set's bundle."""
    return {"mode": "time_resolved", "tf_degree": "static", "sets": {k: s.record for k, s in tw.sets.items()}}


def write_reports(tw: TimeWeights, output_dir) -> Path:
    """The tables of the three readings of α(t) in ``<output_dir>/time_resolved_weights``."""
    folder = Path(output_dir) / REPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    bands_table(tw).to_csv(folder / "edge_bands.csv", index=False)
    resolved_table(tw).to_csv(folder / "resolved_edges.csv", index=False)
    handover_table(tw).to_csv(folder / "kinase_handover.csv", index=False)
    drive_correction_table(tw).to_csv(folder / "drive_correction.csv", index=False)
    return folder


def static_problem(problem):
    """``problem`` with the static weights (same data, bounds and prior), for the comparison."""
    import copy

    net = copy.copy(problem.net)
    net.sys = problem.sys.private()
    net.sys.time_weights = None
    twin = copy.copy(problem)
    twin.net = net
    twin._objectives = {}
    return twin


def compare(problem, theta, output_dir, static_run: str = "") -> dict:
    """PhosKinTime's own criterion, static against time-resolved, written to ``comparison.json``: the time-resolved
    fit at θ̂; the static weights at the same θ̂ (not refitted, so it favours the fitted side); and, with
    ``static_run`` (a finished run of the same inputs with weights = "static"), that run's fitted values."""
    twin = static_problem(problem)

    def at(p):
        r = p.terms(theta)
        return {"objective": float(r["objective"]), "data_term": float(r["data_term"])}

    record = {"time_resolved": at(problem), "static_at_the_same_parameters": at(twin), "static_refit": None}
    if static_run:
        fit_json = Path(static_run) / "model_spec" / "fit.json"
        if not fit_json.is_file():
            raise TimeWeightError(f"weights_static_run = {static_run!r}: no {fit_json}")
        fit = json.loads(fit_json.read_text(encoding="utf-8"))
        meta = json.loads((Path(static_run) / "metadata.json").read_text(encoding="utf-8"))
        if (meta.get("network_weights") or {}).get("mode") == "time_resolved":
            raise TimeWeightError(f"weights_static_run = {static_run!r} is itself a time-resolved run")
        record["static_refit"] = {"run": str(static_run), "objective": float(fit["objective"]),
                                  "data_term": float(fit["data_term"])}
    folder = Path(output_dir) / REPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
