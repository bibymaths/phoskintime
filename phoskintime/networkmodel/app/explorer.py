"""The app's Experiment Explorer (step 6): experiments on a run's fitted SBML model, simulated on a dense grid.

The server simulates with ``phoskintime.networkmodel.sim`` (sbmlsim, ``sim.run.TOLERANCES``) in a background thread,
one simulation at a time per app session, and keeps the last results in memory; the page asks for the series it draws
(``series``, ``impact``) and for exports: the data (CSV, Parquet, NumPy ``.npz``), a figure in the CBC 2026 style (PNG
300 dpi or PDF with embedded TrueType fonts) and, per scenario, the SBML model as simulated (structural changes, the
parameter values and the timed changes as events), checked with libSBML. Nothing is written into the run folder.

Variables: every state of the model (``sim.run.outputs``: mRNA, protein forms, total protein) and the assignment
rules of the drives and rates: ``S_<site>`` (phosphorylation drive of a site), ``K_<kinase>`` (kinase drive),
``Kt_<kinase>`` (kinase activity c_k·K), ``TFinput_<gene>`` (TF input), ``synth_<gene>`` (mRNA synthesis rate).

Custom experiments scale fitted parameter values (``Perturbation("set", value=factor × fitted)``), optionally within
a window ``t_on``–``t_off``, and remove interactions (``remove_edge``). "Dephosphorylation" scales ``E_<gene>``; the
TF knobs are the global TF drive ``tf_scale`` and removing a TF → gene interaction.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import threading
from functools import lru_cache
import time as _time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.app.backend import BusyError, EXPERIMENT_PRESETS

#: control -> (SBML id prefix, label, kind of target)
CONTROLS = {
    "kinase_activity": ("ck_", "Kinase activity", "kinase"),
    "mrna_synthesis": ("A_", "mRNA synthesis", "gene"),
    "mrna_degradation": ("B_", "mRNA degradation", "gene"),
    "translation": ("C_", "Translation", "gene"),
    "protein_degradation": ("D_", "Protein degradation", "gene"),
    "dephosphorylation": ("E_", "Dephosphorylation", "gene"),
    "site_loss": ("Dp_", "Phosphosite loss", "site"),
    "tf_drive": ("tf_scale", "Global TF drive", "none"),
}
#: assignment-rule variables reported next to the states
RULE_PREFIXES = ("K", "Kt", "S", "TFinput", "synth")
GROUPS = {"R": "mrna", "P": "protein", "X": "site", "M": "state", "Ptotal": "total", "S": "site_drive",
          "K": "kinase_drive", "Kt": "kinase_activity", "TFinput": "tf_input", "synth": "synthesis"}
QUANTITIES = ("value", "fold_change", "delta", "log2_ratio")
QUANTITY_LABELS = {"value": "Amount (a.u.)", "fold_change": "Fold change (vs baseline time)", "delta": "Δ vs baseline",
                   "log2_ratio": "log₂(perturbed / baseline)"}
MAX_POINTS = 1_000_000  # time points of the fine grid (the plotted variables)
COARSE_POINTS = 2000  # time points of the coarse grid (every variable: impact panels, tables, other plots)
BLOCK_ELEMENTS = 250_000_000  # values one parallel block of scenarios may return (float64: 2 GB)
MAX_DRAW_BYTES = 1_000_000_000  # the float32 stack of one scenario's posterior draws
MAX_ROWS_EXPORT = 20_000_000  # rows of a long-table export (CSV, Parquet)
MAX_ELEMENTS = 400_000_000  # values per result (float32: 1.6 GB)
CACHE_ELEMENTS = 600_000_000  # values kept over all cached results (float32: 2.4 GB)

# The CBC 2026 poster style (tools/cbc_dec_26.py)
BLUE, RUST, PURPLE = "#14667d", "#a34c23", "#795897"
SERIES_COLORS = [RUST, PURPLE, "#287962", "#9a7104", BLUE, "#b76a3b", "#3c3558", "#a62e63", "#007777", "#d0a600"]
BASELINE_COLOR = "#8a8f98"
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
         "pdf.fonttype": 42, "path.simplify": False}

_SITE = re.compile(r"^(.+)_([STY])_(\d+)$")


# ------------------------------------------------------------------------------------------------- labels

def site_label(site: str) -> str:
    """``EGFR_Y_1172`` -> ``EGFR pY1172`` (other site ids: underscores as spaces)."""
    m = _SITE.match(site)
    return f"{m.group(1)} p{m.group(2)}{m.group(3)}" if m else site.replace("_", " ")


def label(var: str) -> str:
    """A readable label of a variable id (see the module docstring)."""
    head, _, rest = var.partition("_")
    if not rest:
        return var
    if head == "R":
        return f"{rest} mRNA"
    if head == "P":
        return f"{rest} protein (unmodified)"
    if head == "X":
        return site_label(rest)
    if head == "M":
        gene, _, k = rest.rpartition("_")
        return f"{gene} state {k}" if gene else var
    if head == "Ptotal":
        return f"{rest} total protein"
    if head == "S":
        return f"{site_label(rest)} phosphorylation drive"
    if head == "K":
        return f"{rest} kinase drive"
    if head == "Kt":
        return f"{rest} kinase activity (c_k·K)"
    if head == "TFinput":
        return f"{rest} TF input"
    if head == "synth":
        return f"{rest} mRNA synthesis rate"
    return var


def owner(var: str, genes) -> str | None:
    """The gene a variable belongs to: the longest gene id equal to, or a prefix (``gene_``) of, the id's rest."""
    rest = var.partition("_")[2]
    best = None
    for g in genes:
        if (rest == g or rest.startswith(g + "_")) and (best is None or len(g) > len(best)):
            best = g
    return best


def _uses(formula: str, identifier: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(identifier)}(?![A-Za-z0-9_])", formula) is not None


def _slug(text: str, limit: int) -> str:
    s = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(text)).strip("-")
    return s[:limit].rstrip("-") or "x"


def _clean(a) -> list:
    """A float array as a JSON-safe list (NaN and ±inf -> None)."""
    a = np.asarray(a, dtype=float)
    return [x if np.isfinite(x) else None for x in a.tolist()] if a.ndim == 1 else [_clean(r) for r in a]


# --------------------------------------------------------------------------------------------- experiments

def dense_grid(t_end: float, n: int, spacing: str) -> tuple:
    """Output times: ``n`` points from 0 to ``t_end``, linear, or log-spaced from ``t_end`` · 1e-4 with t = 0 first."""
    t_end, n = float(t_end), int(n)
    if not t_end > 0:
        raise ValueError("the end time must be > 0 min")
    if not 2 <= n <= MAX_POINTS:
        raise ValueError(f"the number of time points must be in 2..{MAX_POINTS}")
    if spacing == "linear":
        t = np.linspace(0.0, t_end, n)
    elif spacing == "log":
        t = np.concatenate([[0.0], np.geomspace(t_end * 1e-4, t_end, n - 1)])
    else:
        raise ValueError("spacing must be 'linear' or 'log'")
    return tuple(float(x) for x in t)


def build_experiments(model, spec: dict, times: tuple) -> list:
    """The experiments of a spec (see ``Explorer.start``): the unperturbed baseline first, then the preset's or the
    custom experiment."""
    from phoskintime.networkmodel.sim.experiments import Experiment, Perturbation, SpecError, preset
    from phoskintime.networkmodel.sim.model import sbml_id

    name = str(spec.get("preset") or "custom")
    if name == "pulse":  # the preset adds t_off to its times: every scenario shares one grid
        times = tuple(sorted(set(times) | {float(spec.get("t_off", 30.0))}))
    out = [Experiment("baseline", times=times, description="the fitted model, unperturbed")]
    if name != "custom":
        if name not in EXPERIMENT_PRESETS:
            raise SpecError(f"unknown experiment {name!r}")
        if name == "timecourse":
            return out
        return out + preset(name, model, target=spec.get("target") or None, fraction=float(spec.get("fraction", 0.5)),
                            times=times, t_off=float(spec.get("t_off", 30.0)))
    perts = []
    for c in spec.get("controls") or []:
        key = c.get("control")
        if key not in CONTROLS:
            raise SpecError(f"unknown control {key!r}")
        prefix, title, kind = CONTROLS[key]
        scale = float(c.get("scale", 1.0))
        if scale < 0:
            raise SpecError(f"{title}: the scale must be >= 0")
        window = {k: (float(c[k]) if c.get(k) not in (None, "") else None) for k in ("t_on", "t_off")}
        if window["t_on"] is not None and window["t_on"] < 0:
            raise SpecError(f"{title}: 'from' must be >= 0 min")
        if window["t_off"] is not None and not window["t_off"] > (window["t_on"] or 0.0):
            raise SpecError(f"{title}: 'to' must be later than 'from' (and > 0 min)")
        targets = ["tf_scale"] if kind == "none" else [prefix + sbml_id(t) for t in c.get("targets") or []]
        for pid in targets:
            if pid not in model.parameters:
                raise SpecError(f"{title}: the model has no parameter {pid}")
            perts.append(Perturbation("set", pid, value=scale * model.parameters[pid], **window))
    for e in spec.get("edges") or []:
        if e.get("kinase"):
            perts.append(Perturbation("remove_edge", kinase=str(e["kinase"]), site=str(e.get("site", ""))))
        else:
            perts.append(Perturbation("remove_edge", tf=str(e.get("tf", "")), gene=str(e.get("gene", ""))))
    if not perts:
        raise SpecError("the custom experiment has no perturbation: set a scale other than 1 or remove an interaction")
    return out + [Experiment("custom", tuple(perts), times, description=describe(spec))]


def describe(spec: dict) -> str:
    """The experiment in one short line (figure captions)."""
    name = str(spec.get("preset") or "custom")
    if name != "custom":
        bits = [name, str(spec.get("target") or "")]
        if name in ("inhibit", "knockdown"):
            bits.append(f"fraction {float(spec.get('fraction', 0.5)):g}")
        if name == "pulse":
            bits.append(f"withdrawn at {float(spec.get('t_off', 30.0)):g} min")
        return " ".join(b for b in bits if b)
    parts = []
    for c in spec.get("controls") or []:
        title = CONTROLS.get(c.get("control"), ("", c.get("control"), ""))[1]
        who = ",".join(c.get("targets") or []) or "all"
        win = f" [{c.get('t_on') or 0}–{c['t_off']} min]" if c.get("t_off") not in (None, "") else ""
        parts.append(f"{title} {who} ×{float(c.get('scale', 1)):g}{win}")
    for e in spec.get("edges") or []:
        parts.append(f"−{e['kinase']}→{e.get('site')}" if e.get("kinase") else f"−{e.get('tf')}→{e.get('gene')}")
    return "custom: " + "; ".join(parts)


#: control -> (abbreviation, full form) for plot titles and captions
CONTROL_ABBR = {"kinase_activity": ("KA", "kinase activity c_k"), "mrna_synthesis": ("TX", "mRNA synthesis (basal transcription A)"),
                "mrna_degradation": ("RD", "mRNA degradation B"), "translation": ("TL", "translation C"),
                "protein_degradation": ("PD", "protein degradation D"), "dephosphorylation": ("DP", "dephosphorylation E"),
                "site_loss": ("SL", "phosphosite loss Dp"), "tf_drive": ("TF", "global TF drive tf_scale")}


def abbreviation(spec: dict) -> tuple[str, str]:
    """(short form for plot titles, full form for captions) of an experiment: KO, KD, INH, Inhibitor (dose
    response), PW (pulse withdrawal), D5, Fitted, and for a custom experiment one code per control (KA, TX, RD, TL, PD,
    DP, SL, TF) and ΔE per removed interaction; the targets follow the code."""
    name = str(spec.get("preset") or "custom")
    tgt = str(spec.get("target") or "")
    f = float(spec.get("fraction", 0.5))
    if name == "knockout":
        return f"KO-{tgt}", f"KO = knockout: catalytic activity c_k of {tgt} set to 0"
    if name == "knockdown":
        return f"KD-{tgt}", f"KD = knockdown: basal transcription A of {tgt} × {1 - f:g} (fraction {f:g} removed)"
    if name == "inhibit":
        return f"INH-{tgt}", f"INH = inhibitor: catalytic activity c_k of {tgt} × {1 - f:g} (fraction {f:g} inhibited)"
    if name == "dose_response":
        return (f"Inhibitor-{tgt}", f"Inhibitor = dose response: catalytic activity c_k of {tgt} inhibited by 0, 10, 25, "
                                    "50, 75, 90 and 100 %")
    if name == "pulse":
        return f"PW-{tgt}", f"PW = pulse withdrawal: the stimulus of {tgt} withdrawn at {float(spec.get('t_off', 30)):g} min"
    if name == "d5":
        return "D5", "D5 = design D5: every kinase inhibited to 50 % and every gene's transcription halved, one scenario each"
    if name == "timecourse":
        return "Fitted", "Fitted = the fitted model, unperturbed"
    short, full = [], []
    for c in spec.get("controls") or []:
        code, what = CONTROL_ABBR.get(c.get("control"), ("?", str(c.get("control"))))
        who = "+".join(c.get("targets") or []) or "all"
        sc = float(c.get("scale", 1))
        win = f" from {float(c.get('t_on') or 0):g} to {float(c['t_off']):g} min" if c.get("t_off") not in (None, "") else ""
        short.append(f"{code}×{sc:g}-{who}" if who != "all" else f"{code}×{sc:g}")
        full.append(f"{code} = {what} × {sc:g} for {who}{win}")
    edges = []
    for e in spec.get("edges") or []:
        a, b = (e.get("kinase"), site_label(str(e.get("site")))) if e.get("kinase") else (e.get("tf"), e.get("gene"))
        edges.append(f"{a}→{b}")
    if edges:
        short.append("ΔE-" + "+".join(edges))
        full.append("ΔE = removed interaction(s): " + ", ".join(edges))
    return " · ".join(short) or "custom", "; ".join(full) or "custom experiment"


def scenario_label(name: str) -> str:
    """A scenario in a legend: a dose of a dose response as "25 % inhibited" ("0 % (fitted)"), others as named."""
    m = re.search(r"\[([0-9.eE+-]+)\]$", name)
    if not m:
        return name
    f = float(m.group(1))
    return "0 % (fitted)" if f == 0 else f"{round(f * 100):g} % inhibited"


def short_name(spec: dict) -> str:
    """A short file-name part of a custom experiment: ``ck-EGFR-x0_rm-EGFR-Y1172`` (at most 32 characters)."""
    bits = []
    for c in spec.get("controls") or []:
        code = CONTROLS.get(c.get("control"), ("x_",))[0].rstrip("_")
        who = "+".join(c.get("targets") or []) or "all"
        bits.append(f"{code}-{who}-x{float(c.get('scale', 1)):g}")
    for e in spec.get("edges") or []:
        a, b = (e.get("kinase"), e.get("site")) if e.get("kinase") else (e.get("tf"), e.get("gene"))
        lab = site_label(str(b)) if e.get("kinase") else str(b)
        gene, _, rest = lab.partition(" ")
        bits.append(f"rm-{a}-{rest if rest and gene == a else lab.replace(' ', '-')}")
    name = "_".join(bits) or "custom"
    while len(name) > 40 and "_" in name:  # drop whole parts, never cut one in half
        name = name.rsplit("_", 1)[0]
    return _slug(name if len(name) <= 40 else name[:40], 40)


def interactions(model) -> dict:
    """Kinase → site edges (``S_<site>`` uses ``Kt_<kinase>``) and TF → gene edges (``TFinput_<gene>`` uses the TF's
    ``TFD_``, ``Ptotal_``, ``Kt_`` or ``K_``)."""
    rules = rules_of(model)
    regulators = sorted(set(model.genes) | set(model.kinases))
    tokens = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    ks, tg = [], []
    for var, f in rules.items():
        head, _, rest = var.partition("_")
        if head not in ("S", "TFinput"):
            continue
        names = set(tokens.findall(f))
        if head == "S":
            ks += [[k, rest] for k in model.kinases if f"Kt_{k}" in names]
        else:
            tg += [[t, rest] for t in regulators if any(f"{p}_{t}" in names for p in ("TFD", "Ptotal", "Kt", "K"))]
    return {"kinase_site": sorted(ks), "tf_gene": sorted(tg)}


def definitions_of(model) -> dict:
    """How each variable is defined, for the page (as sbml4humans shows an element's math and its references;
    MIT, © 2021-2026 Matthias König, https://github.com/matthiaskoenig/sbml4humans): the assignment rule of a rule variable; for a state its ODE as
    the reactions that produce (+) and consume (−) it, with their rate laws."""
    import libsbml

    out = dict(rules_of(model))
    m = libsbml.readSBMLFromString(model.sbml).getModel()
    terms: dict = {}
    for r in m.getListOfReactions():
        law = libsbml.formulaToL3String(r.getKineticLaw().getMath()) if r.isSetKineticLaw() else r.getId()
        for sign, refs in (("−", r.getListOfReactants()), ("+", r.getListOfProducts())):
            for ref in refs:
                st = ref.getStoichiometry() if ref.isSetStoichiometry() else 1.0
                coef = "" if st == 1 else f"{st:g}·"
                terms.setdefault(ref.getSpecies(), []).append(f"{sign} {coef}[{r.getId()}: {law}]")
    for sid, ts in terms.items():
        out[sid] = f"d{sid}/dt = " + " ".join(ts)
    return {k: readable(v) for k, v in out.items()}


_UNITS = re.compile(r"\s(dimensionless|min|per_min|item|mole|litre|second)\b")


def readable(formula: str) -> str:
    """A formula without its unit annotations and with · for products (as a textbook prints it; sbml4humans)."""
    f = _UNITS.sub("", formula)
    f = re.sub(r"\(time - 0\) / 1\b", "time", f)
    return f.replace(" * ", " · ")


def references(definitions: dict, ids) -> tuple[dict, dict]:
    """(uses, used_by): the variables and parameters a definition names, and the variables naming each id."""
    tokens = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    known = set(ids)
    uses = {v: sorted({x for x in tokens.findall(d.split("=", 1)[-1] if d.startswith("d") else d) if x in known and x != v})
            for v, d in definitions.items()}
    used_by: dict = {}
    for v, xs in uses.items():
        for x in xs:
            used_by.setdefault(x, []).append(v)
    return uses, {k: sorted(v) for k, v in used_by.items()}


def variables_of(model) -> list:
    """Every state (``sim.run.outputs``) and the drive and rate rules (``RULE_PREFIXES``), in that order."""
    states = list(model.species) + sorted(v for v in rules_of(model) if v.startswith("Ptotal_"))  # sim.run.outputs
    seen = set(states)
    rules = sorted(v for v in rules_of(model) if v.partition("_")[0] in RULE_PREFIXES and v not in seen)
    return states + rules


_RULES: OrderedDict = OrderedDict()


def rules_of(model) -> dict:
    """``model.rules()`` (assignment rules as formulas), parsed once per model (by sha256; the last 2 kept)."""
    if model.sha256 not in _RULES:
        _RULES[model.sha256] = model.rules()
        while len(_RULES) > 2:
            _RULES.popitem(last=False)
    return _RULES[model.sha256]


# -------------------------------------------------------------------------------------------- simulation

class _Stopped(Exception):
    pass


def new_result(scenarios, perturbations, variables, coarse, focus, fine) -> dict:
    """An empty result (NaN until a scenario is simulated): the coarse grid for every variable, the fine grid for
    the focus variables (None when the grid needs no fine level)."""
    S = len(scenarios)
    res = {"time": np.asarray(coarse, float), "scenarios": list(scenarios), "perturbations": dict(perturbations),
           "variables": list(variables), "values": np.full((S, len(coarse), len(variables)), np.nan, np.float32),
           "ready": np.zeros(S, bool), "bands": None, "fine": None}
    if fine is not None:
        res["fine"] = {"time": np.asarray(fine, float), "values": {v: np.full((S, len(fine)), np.nan, np.float32)
                                                                     for v in focus}, "ready": {v: np.zeros(S, bool) for v in focus}}
    return res


def _groups(model, scenarios, perturbations, tmp: Path, simulator) -> list:
    """Scenarios grouped by model structure: [(loaded model, [scenario indices])], the baseline's group first."""
    from phoskintime.networkmodel.sim.experiments import apply_structure

    groups: dict = {}
    for i, name in enumerate(scenarios):
        sbml = apply_structure(model, perturbations[name])
        h = hashlib.sha256(sbml.encode()).hexdigest()
        if h not in groups:
            f = tmp / f"m{len(groups)}.xml"
            f.write_text(sbml, encoding="utf-8")
            groups[h] = (simulator.load(f), [])
        groups[h][1].append(i)
    return sorted(groups.values(), key=lambda g: g[1][0])


def run_scenarios(model, res: dict, keep: list, grid, target, *, t_end: float, stop, progress, simulator, groups):
    """Simulate every scenario of ``res`` as parallel sbmlsim scans (one per model structure, in blocks of
    scenarios), keeping ``keep`` on ``grid``; ``target(indices, block)`` stores each block (block[var]: [n, T]).
    Scenarios of a block are simulated on the engine's threads (all CPUs)."""
    from sbmlsim.simulation import Dimension, Scan

    from phoskintime.networkmodel.sim.experiments import parameter_changes
    from phoskintime.networkmodel.sim.run import _simulation

    grid = np.asarray(grid, float)
    per_point = max(1, len(grid) * len(keep))
    block = max(1, min(256, BLOCK_ELEMENTS // per_point))
    for loaded, idx in groups:
        sims = {}
        for i in idx:
            before, timed = parameter_changes(model, res["perturbations"][res["scenarios"][i]])
            sims[str(i)] = _simulation((0.0, float(t_end)), before, timed)
        scan = Scan(simulation=next(iter(sims.values())), dimensions=(Dimension("scenario", simulations=sims),))
        for a in range(0, len(idx), block):
            if stop():
                raise _Stopped()
            b = min(len(idx), a + block)
            r = simulator.run(loaded, scan, keep=list(keep), time=grid, points=range(a, b))
            target(idx[a:b], {v: np.asarray(r.ds[v].values, dtype=np.float32).reshape(b - a, len(grid)) for v in keep})
            progress(b - a)


def run_bands(model, res: dict, draws, groups, simulator, stop):
    """Posterior bands (2.5, 50, 97.5 % of the value) on the coarse grid, draw by draw (presets only)."""
    from phoskintime.networkmodel.sim.run import QUANTILES, _simulate_one

    times = tuple(res["time"])
    bands = {}
    for loaded, idx in groups:
        for i in idx:
            name = res["scenarios"][i]
            stack = np.empty((len(draws), len(times), len(res["variables"])), dtype=np.float32)
            for d, row in enumerate(draws.to_dict("records")):
                if stop():
                    raise _Stopped()
                stack[d] = _simulate_one(simulator, loaded, model, times, res["perturbations"][name], res["variables"],
                                         values=dict(row))[1]
            q = np.nanquantile(stack, QUANTILES, axis=0)
            bands[name] = {f"{x:g}": q[k].astype(np.float32) for k, x in enumerate(QUANTILES)}
    return bands


def baseline_index(time, variables, baseline_times: dict) -> np.ndarray:
    """Per variable, the grid index of its fold-change reference: the run's baseline time of its layer (mRNA:
    ``rna``, e.g. 4 min; everything else: ``protein``/``phospho``, usually 0), as the fit and its data use it."""
    t = np.asarray(time, float)
    bt = {k: float(v) for k, v in (baseline_times or {}).items()}
    at = lambda x: int(np.argmin(np.abs(t - x)))  # noqa: E731
    rna, other = at(bt.get("rna", 0.0)), at(bt.get("protein", 0.0))
    return np.array([rna if v.startswith(("R_", "synth_", "TFinput_")) else other for v in variables], dtype=int)


def derive(q: str, v, base, ref_index: int):
    """A derived quantity (``QUANTITIES``) of a curve ``v`` against the baseline curve ``base`` (in their own float
    type: float32 curves stay float32)."""
    v, base = np.asarray(v), np.asarray(base)
    with np.errstate(divide="ignore", invalid="ignore"):
        if q == "value":
            return v
        if q == "fold_change":
            ref = v[int(ref_index)]
            return v / np.where(np.abs(ref) > 1e-12, ref, np.nan)
        if q == "delta":
            return v - base
        if q == "log2_ratio":
            return np.log2(v / base)
    raise ValueError(f"quantity must be one of {QUANTITIES}")


def quantity(result: dict, q: str, scenario_index: int, var_index) -> np.ndarray:
    """One derived quantity of a scenario on the coarse grid, [T] or [T, V'] for the given variable indices."""
    v = result["values"][scenario_index][:, var_index].astype(float)
    base = result["values"][0][:, var_index].astype(float)
    if q == "fold_change":
        idx = np.asarray(result["fc_index"])[var_index]
        ref = v[idx, np.arange(v.shape[1])] if v.ndim > 1 else v[int(idx)]
        with np.errstate(divide="ignore", invalid="ignore"):
            return v / np.where(np.abs(ref) > 1e-12, ref, np.nan)
    return derive(q, v, base, 0)


def curve(result: dict, var: str, scenario: str):
    """(time, values, source) of one variable and scenario: the fine grid when it holds the variable for the
    scenario and the baseline, else the coarse grid."""
    si = result["scenarios"].index(scenario)
    fine = result.get("fine")
    if fine and var in fine["values"] and fine["ready"][var][si] and fine["ready"][var][0]:
        return fine["time"], fine["values"][var][si], fine["values"][var][0], "fine"
    vi = result["variables"].index(var)
    return result["time"], result["values"][si][:, vi], result["values"][0][:, vi], "coarse"


def m4(t, curves, t0=None, t1=None, px: int = 1200):
    """Indices to draw ``curves`` (arrays on ``t``) within [t0, t1] with at most ~4 points per pixel column: the
    first, last, minimum and maximum of every column of every curve (M4 decimation), so peaks survive. Vectorised over
    the curves (one pass over [curves, columns, points per column])."""
    t = np.asarray(t, float)
    lo = 0 if t0 is None else max(0, int(np.searchsorted(t, t0, "left")) - 1)
    hi = t.size if t1 is None else min(t.size, int(np.searchsorted(t, t1, "right")) + 1)
    n = hi - lo
    cols = max(16, int(px))
    if n <= 4 * cols:
        return np.arange(lo, hi)
    L = n // cols  # the last n - cols * L points join the last column through its end index
    seg = np.stack([np.asarray(c)[lo:lo + cols * L] for c in curves]).reshape(len(curves), cols, L)
    bad = np.isnan(seg)
    if bad.any():
        mn = np.where(bad, np.inf, seg).argmin(axis=2)
        mx = np.where(bad, -np.inf, seg).argmax(axis=2)
    else:
        mn, mx = seg.argmin(axis=2), seg.argmax(axis=2)
    base = lo + np.arange(cols) * L
    keep = np.concatenate([base, base + L - 1, [hi - 1], (base + mn).ravel(), (base + mx).ravel()])
    return np.unique(keep)


# --------------------------------------------------------------------------------------------- the session

class Explorer:
    """The explorer of one app session (see the module docstring)."""

    CACHE = 4
    MODELS = 2

    def __init__(self, session):
        self.session = session
        self._lock = threading.Lock()
        self._models: OrderedDict = OrderedDict()  # LRU of parsed models (MODELS)
        self._model_lock = threading.Lock()
        self.impact = lru_cache(maxsize=8)(self._impact)
        threading.Thread(target=_warm_matplotlib, daemon=True).start()  # PDF export without the first-import wait
        self._results: OrderedDict = OrderedDict()
        self._curves: OrderedDict = OrderedDict()  # derived curves of recent plots (LRU)
        self._job = {"key": None, "state": "idle", "done": 0, "total": 0, "message": "", "thread": None,
                     "stop": False}

    # ---------------------------------------------------------------------------------------- the model

    def _model(self, project, run):
        """(run folder, FittedModel, its metadata), cached by the model file's mtime."""
        from phoskintime.networkmodel import sim

        run_dir = self.session._finished(project, run)
        path = run_dir / "model" / "model.xml"
        if not path.is_file():
            raise FileNotFoundError(f"run {run} has no model/model.xml")
        key = (str(path), path.stat().st_mtime_ns)
        with self._model_lock:
            if key in self._models:
                self._models.move_to_end(key)
                return self._models[key]
            model = sim.load(run_dir)
            genes = sorted(set(model.genes) | set(model.kinases))
            variables = variables_of(model)
            definitions = definitions_of(model)
            uses, used_by = references(definitions, list(variables) + list(model.parameters))
            params: dict = {}
            for pid, val in model.parameters.items():
                g = owner(pid, genes)
                if g:
                    params.setdefault(g, {})[pid] = val
            info = {"kinases": model.kinases, "genes": model.genes,
                    "sites": sorted(k[3:] for k in model.parameters if k.startswith("Dp_")),
                    "variables": [{"id": v, "label": label(v), "group": GROUPS.get(v.partition("_")[0], "other"),
                                   "gene": owner(v, genes), "definition": definitions.get(v, ""),
                                   "uses": uses.get(v, []), "used_by": used_by.get(v, [])}
                                  for v in variables],
                    "parameters": params,
                    "controls": [{"key": k, "label": t, "target": kind} for k, (_, t, kind) in CONTROLS.items()],
                    "edges": interactions(model), "presets": list(EXPERIMENT_PRESETS), "quantities": list(QUANTITIES),
                    "draws": (run_dir / "posterior" / "posterior_samples.csv").is_file(),
                    "family": _family(run_dir, model)}
            self._models[key] = (run_dir, model, info)
            threading.Thread(target=_warm, args=(path,), daemon=True).start()
            while len(self._models) > self.MODELS:
                self._models.popitem(last=False)
            return self._models[key]

    def model_info(self, project, run) -> dict:
        return {**self._model(project, run)[2], "run": run}

    # ------------------------------------------------------------------------------------------ the job

    def start(self, spec: dict) -> dict:
        """Start a simulation of ``spec``: ``{project, run, preset, target, fraction, t_off, controls, edges,
        grid: {t_end, n, spacing}, bands, focus}``; returns ``{key, state}``. ``focus``: the plotted variables,
        simulated on the fine grid when ``n`` exceeds ``COARSE_POINTS`` (every variable on the coarse grid). A result in
        memory is reused; focus variables it lacks are added (``refine``)."""
        if not isinstance(spec, dict):
            raise ValueError("the request body must be an experiment")
        project, run = spec.get("project"), spec.get("run")
        run_dir, model, info = self._model(project, run)
        grid = spec.get("grid") or {}
        t_end, n, spacing = float(grid.get("t_end", 960.0)), int(grid.get("n", 1000)), grid.get("spacing", "log")
        fine = dense_grid(t_end, n, spacing) if n > COARSE_POINTS else None
        coarse = dense_grid(t_end, min(n, COARSE_POINTS), spacing)
        experiments = build_experiments(model, spec, coarse)
        coarse = experiments[0].times  # with a pulse's withdrawal time
        canon = {k: spec.get(k) for k in ("project", "run", "preset", "target", "fraction", "t_off", "controls",
                                          "edges", "grid", "bands")}
        key = hashlib.sha256(json.dumps({**canon, "model": model.sha256}, sort_keys=True, default=str).encode()
                             ).hexdigest()[:16]
        names = {v["id"] for v in info["variables"]}
        focus = [v for v in (spec.get("focus") or []) if v in names][:48] if fine is not None else []
        with self._lock:
            if self._job["state"] == "running":
                raise BusyError("a simulation is already running: stop it first")
            if key in self._results:
                self._results.move_to_end(key)
                r = self._results[key]
                missing = [v for v in focus if not (r["fine"] and v in r["fine"]["values"])]
                if r["ready"].all() and not missing:
                    self._job.update(key=key, state="finished", done=1, total=1, message="from memory", stop=False)
                    return {"key": key, "state": "finished"}
                if r["ready"].all():
                    return self._refine_locked(key, r, missing)
            draws = None
            if spec.get("bands") and spec.get("preset", "custom") != "custom" and info["draws"]:
                from phoskintime.networkmodel.sim.run import load_draws
                draws = load_draws(run_dir, "laplace", n=200)
            scen = [(nm, pt) for e in experiments for nm, pt in e.scenarios()]
            variables = [v["id"] for v in info["variables"]]
            S = len(scen)
            size = S * len(coarse) * len(variables) * (4 if draws is not None else 1) + S * (len(fine or ())) * len(focus)
            if size > MAX_ELEMENTS:
                raise ValueError(f"{S} scenario(s) × {len(focus)} plotted variable(s) × {len(fine or ()):,} points need "
                                 f"{size:,} values (limit {MAX_ELEMENTS:,}): plot fewer variables, or use fewer time points")
            if draws is not None and len(draws) * len(coarse) * len(variables) * 4 > MAX_DRAW_BYTES:
                raise ValueError("posterior bands need too much memory: use fewer time points")
            res = new_result([s[0] for s in scen], dict(scen), variables, coarse, focus, fine)
            abbr, abbr_long = abbreviation(spec)
            meta = {"spec": canon, "description": describe(spec), "run": run, "family": info["family"],
                    "abbr": abbr, "abbr_long": abbr_long,
                    "baseline_times": _baseline_times(run_dir), "t_end": t_end,
                    "model_sha256": model.sha256, "created": datetime.now().isoformat(timespec="seconds")}
            res.update(meta=meta, model=model, experiments=experiments,
                       fc_index=baseline_index(res["time"], variables, meta["baseline_times"]))
            self._insert(key, res)
            total = S * (2 if focus else 1) + (S if draws is not None else 0)
            t = threading.Thread(target=self._work, args=(key, res, focus, draws), daemon=True)
            self._job.update(key=key, state="running", done=0, total=total, message="", stop=False, thread=t)
            t.start()
        return {"key": key, "state": "running"}

    def _refine_locked(self, key, r, missing):
        """Add focus variables to a finished result's fine grid (the caller holds ``self._lock``)."""
        S, Tf = len(r["scenarios"]), len(r["fine"]["time"])
        if _elements(r) + S * Tf * len(missing) > MAX_ELEMENTS:
            raise ValueError(f"{len(missing)} more variable(s) at full resolution would need {S * Tf * len(missing):,} more values "
                             f"(limit {MAX_ELEMENTS:,} per result): plot fewer variables, or use fewer time points")
        for v in missing:
            r["fine"]["values"][v] = np.full((S, Tf), np.nan, np.float32)
            r["fine"]["ready"][v] = np.zeros(S, bool)
        t = threading.Thread(target=self._work, args=(key, r, missing, None, True), daemon=True)
        self._job.update(key=key, state="running", done=0, total=S, message="", stop=False, thread=t)
        t.start()
        return {"key": key, "state": "running"}

    def _insert(self, key, res):
        """Keep a result (the caller holds ``self._lock``); evict the oldest beyond ``CACHE`` or ``CACHE_ELEMENTS``."""
        self._results[key] = res
        evicted = False
        while len(self._results) > self.CACHE or (len(self._results) > 1 and sum(
                _elements(r) for r in self._results.values()) > CACHE_ELEMENTS):
            self._results.popitem(last=False)
            evicted = True
        if evicted:
            self.impact.cache_clear()  # its entries may belong to an evicted result

    def _work(self, key, res, focus, draws, refine_only=False):
        from sbmlsim.simulator import Simulator

        from phoskintime.networkmodel.sim.run import TOLERANCES

        t0 = _time.perf_counter()
        stop = lambda: self._job["stop"]  # noqa: E731
        model, t_end = res["model"], res["meta"]["t_end"]
        try:
            sim = Simulator()
            sim.set_integrator_settings(**TOLERANCES)
            with tempfile.TemporaryDirectory(prefix="phoskintime_explorer_") as tmp:
                groups = _groups(model, res["scenarios"], res["perturbations"], Path(tmp), sim)
                if not refine_only:
                    def coarse(idx, block):
                        arr = np.stack([block[v] for v in res["variables"]], axis=-1)
                        res["values"][idx] = arr
                        res["ready"][idx] = True
                    run_scenarios(model, res, res["variables"], res["time"], coarse, t_end=t_end, stop=stop,
                                  progress=self._progress, simulator=sim, groups=groups)
                if focus:
                    def fine(idx, block):
                        for v in focus:
                            res["fine"]["values"][v][idx] = block[v]
                            res["fine"]["ready"][v][idx] = True
                    run_scenarios(model, res, focus, res["fine"]["time"], fine, t_end=t_end, stop=stop,
                                  progress=self._progress, simulator=sim, groups=groups)
                if draws is not None:
                    res["bands"] = run_bands(model, res, draws, groups, sim, stop)
                    self._progress(len(res["scenarios"]))
        except _Stopped:
            with self._lock:
                if not res["ready"].all():
                    self._results.pop(key, None)
            self._job.update(state="stopped", message="stopped")
            return
        except Exception as exc:  # noqa: BLE001 - reported to the page
            with self._lock:
                if not res["ready"].all():
                    self._results.pop(key, None)
            self._job.update(state="failed", message=self.session._hide(f"{type(exc).__name__}: {exc}"))
            return
        fine_n = len(res["fine"]["time"]) if res["fine"] else 0
        msg = (f"{len(res['scenarios'])} scenario(s), {res['time'].size} times"
               + (f" (plotted variables: {fine_n:,})" if fine_n else "") + f", {_time.perf_counter() - t0:.1f} s")
        self._job.update(state="finished", message=msg)

    def _progress(self, n):
        self._job.update(done=self._job["done"] + int(n))

    def status(self) -> dict:
        return {k: v for k, v in self._job.items() if k not in ("thread", "stop")}

    def stop(self) -> dict:
        if self._job["state"] == "running":
            self._job["stop"] = True
        return self.status()

    def impact_json(self, key, scenario, modality) -> dict:
        """``impact`` for the page: the 15 strongest Δ curves and an envelope of the others (no full curves)."""
        return {k: v for k, v in self.impact(key, scenario, modality).items() if k != "delta_full"}

    def _result(self, key) -> dict:
        if key not in self._results:
            raise KeyError("this result is no longer in memory: run the experiment again")
        return self._results[key]

    # -------------------------------------------------------------------------------------------- queries

    def result_info(self, key) -> dict:
        r = self._result(key)
        fine = r["fine"]
        return {"key": key, "scenarios": r["scenarios"], "ready": [s for s, ok in zip(r["scenarios"], r["ready"]) if ok],
                "variables": r["variables"], "n_times": int(r["time"].size), "t_end": float(r["time"][-1]),
                "fine": {"n_times": int(fine["time"].size), "variables": list(fine["values"])} if fine else None,
                "bands": r["bands"] is not None, "meta": r["meta"]}

    def plot_data(self, key, variables, q, scenarios, t0=None, t1=None, px=1200, observed=False) -> list:
        """Per variable, the curves to draw: baseline and ``scenarios`` (those simulated so far), the quantity ``q``,
        decimated to ``px`` pixel columns within [t0, t1] (``m4``) from the finest grid that holds them; bands and
        observed points when present. Returns [{var, label, source, n_total, time, series: {name: array}, bands,
        observed}]."""
        r = self._result(key)
        if not r["ready"][0]:
            return []
        names = set(r["variables"])
        scen = [s for s in scenarios if s in r["scenarios"] and s != "baseline"] or r["scenarios"][1:2]
        scen = [s for s in scen if r["ready"][r["scenarios"].index(s)]]
        run_dir = _run_dir(self, r) if observed and q == "fold_change" else None
        obs = observed_points(run_dir, variables) if run_dir else {}
        out = []
        for v in [x for x in variables if x in names]:
            curves, source = {}, "coarse"
            tt = None
            for s in ["baseline", *scen]:
                t, y, base, src = curve(r, v, s)
                if tt is None or t.size > tt.size:
                    tt, source = t, src
                curves[s] = (t, y, base)
            vi = r["variables"].index(v)
            ref_t = r["time"][int(r["fc_index"][vi])]
            series = self._derived(key, v, q, tuple(curves), source, tt.size, lambda: {
                s: derive(q, *((y, base) if t.size == tt.size else (np.interp(tt, t, y).astype(np.float32),
                                                                         np.interp(tt, t, base).astype(np.float32))),
                          int(np.argmin(np.abs(tt - ref_t)))).astype(np.float32, copy=False)
                for s, (t, y, base) in curves.items()})
            idx = m4(tt, list(series.values()), t0, t1, px)
            item = {"var": v, "label": label(v), "source": source, "n_total": int(tt.size), "time": tt[idx],
                    "series": {s: a[idx].astype(np.float32) for s, a in series.items()}, "bands": {},
                    "observed": obs.get(v)}
            if r["bands"] and q in ("value", "fold_change"):
                for s in scen:
                    b = r["bands"].get(s)
                    if b:
                        lo = _band(b["0.025"][:, vi], r, s, vi, q)
                        hi = _band(b["0.975"][:, vi], r, s, vi, q)
                        item["bands"][s] = (np.interp(item["time"], r["time"], hi).astype(np.float32),
                                            np.interp(item["time"], r["time"], lo).astype(np.float32))
            out.append(item)
        return out

    def _derived(self, key, var, q, scenarios, source, n, compute) -> dict:
        """Derived curves of one plot, kept for the last few plots (panning and zooming reuse them)."""
        k = (key, var, q, scenarios, source, n)
        with self._lock:
            if k in self._curves:
                self._curves.move_to_end(k)
                return self._curves[k]
        val = compute()
        with self._lock:
            self._curves[k] = val
            while len(self._curves) > 64 or sum(a.size for d in self._curves.values() for a in d.values()) > 60_000_000:
                self._curves.popitem(last=False)
        return val

    def plot_binary(self, *args, **kwargs) -> bytes:
        """``plot_data`` as one binary message: a little-endian uint32 header length, the JSON header (padded to 8
        bytes) and, per plot, its times (float64), its curves and its band edges (float32, each padded to 8 bytes),
        in the order the header lists them."""
        plots = self.plot_data(*args, **kwargs)
        blobs, header = [], []
        for p in plots:
            n = int(p["time"].size)
            blobs.append(np.ascontiguousarray(p["time"], dtype="<f8").tobytes())
            for s in p["series"]:
                blobs.append(_pad8(np.ascontiguousarray(p["series"][s], dtype="<f4").tobytes()))
            for s in p["bands"]:
                for edge in p["bands"][s]:
                    blobs.append(_pad8(np.ascontiguousarray(edge, dtype="<f4").tobytes()))
            header.append({"var": p["var"], "label": p["label"], "source": p["source"], "n_total": p["n_total"],
                           "n": n, "series": list(p["series"]), "bands": list(p["bands"]), "observed": p["observed"]})
        head = _pad8(json.dumps({"plots": header}, separators=(",", ":")).encode(), b" ")
        return len(head).to_bytes(4, "little") + b"\0" * 4 + head + b"".join(blobs)

    def _impact(self, key, scenario, modality) -> dict:
        """Per-gene end-point log2 ratio, area of |Δ| and Δ over time (memoised per key, scenario and layer as
        ``self.impact``; a key names one simulated result, so a cached answer never goes stale)."""
        r = self._result(key)
        if scenario not in r["scenarios"] or scenario == "baseline":
            scenario = r["scenarios"][1] if len(r["scenarios"]) > 1 else "baseline"
        si, idx, t = r["scenarios"].index(scenario), {v: i for i, v in enumerate(r["variables"])}, r["time"]
        if not (r["ready"][si] and r["ready"][0]):
            raise FileNotFoundError(f"{scenario} is still being simulated")
        model = r["model"]
        rows, delta = [], {}
        for g in model.genes:
            v = f"R_{g}" if modality == "mrna" else (f"Ptotal_{g}" if f"Ptotal_{g}" in idx else f"P_{g}")
            if v not in idx:
                continue
            p, b = r["values"][si][:, idx[v]].astype(float), r["values"][0][:, idx[v]].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                l2 = float(np.log2(p[-1] / b[-1]))
            d = p - b
            area = float(np.trapezoid(np.abs(d), t))
            rows.append({"gene": g, "log2_end": l2 if np.isfinite(l2) else None,
                         "area": area if np.isfinite(area) else None})
            delta[g] = d
        rows.sort(key=lambda x: -abs(x["log2_end"] or 0.0))
        mags = {g: float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0.0 for g, d in delta.items()}
        lines = sorted(mags, key=lambda g: -mags[g])[:15]
        rest = [delta[g] for g in delta if g not in set(lines)]
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            env = (np.nanmin(rest, axis=0), np.nanmax(rest, axis=0)) if rest else None
        return {"scenario": scenario, "modality": modality, "time": _clean(t), "rows": rows, "top": rows[:15],
                "delta": {g: _clean(delta[g]) for g in lines}, "delta_full": delta,
                "envelope": {"lo": _clean(env[0]), "hi": _clean(env[1]), "n": len(rest)} if env else None}

    # -------------------------------------------------------------------------------------------- exports

    def _stem(self, r: dict, scenario: str | None = None) -> str:
        m = r["meta"]
        spec = m["spec"]
        if scenario and scenario not in ("custom",):
            what = scenario
        elif (spec.get("preset") or "custom") == "custom":
            what = short_name(spec)
        else:
            what = "-".join(str(x) for x in (spec["preset"], spec.get("target")) if x)
        return f"{_slug(m['run'], 22)}_{_slug(m['family'], 14)}_{_slug(what, 28)}"

    def export_data(self, key, fmt, variables=None) -> tuple[bytes, str, str]:
        r = self._result(key)
        idx = {v: i for i, v in enumerate(r["variables"])}
        variables = [v for v in (variables or r["variables"]) if v in idx]
        cols = [idx[v] for v in variables]
        if fmt == "npz":
            buf = io.BytesIO()
            extra = {}
            if r["fine"]:  # the plotted variables at full resolution
                fv = [v for v in r["fine"]["values"] if v in set(variables)]
                if fv:
                    extra = {"fine_time": r["fine"]["time"], "fine_variables": np.array(fv),
                             "fine_values": np.stack([r["fine"]["values"][v] for v in fv], axis=-1)}
            np.savez_compressed(buf, time=r["time"], values=r["values"][:, :, cols], scenarios=np.array(r["scenarios"]),
                                variables=np.array(variables), labels=np.array([label(v) for v in variables]),
                                info_json=np.array(json.dumps(r["meta"], default=str)), **extra)
            return buf.getvalue(), f"{self._stem(r)}.npz", "application/octet-stream"
        T = r["time"].size
        rows = len(r["scenarios"]) * T * len(cols)
        if rows > MAX_ROWS_EXPORT:
            raise ValueError(f"{rows:,} rows are too many for a table export (limit {MAX_ROWS_EXPORT:,}): save NumPy, or "
                             "CSV of the plotted variables only")
        frames = []
        for s, name in enumerate(r["scenarios"]):
            q = {k: quantity(r, k, s, cols) for k in QUANTITIES}
            frames.append(pd.DataFrame({"scenario": name, "time": np.repeat(r["time"], len(cols)),
                                        "variable": np.tile(variables, T),
                                        "label": np.tile([label(v) for v in variables], T),
                                        **{k: a.ravel() for k, a in q.items()}}))
        df = pd.concat(frames, ignore_index=True)
        if fmt == "csv":
            return df.to_csv(index=False).encode(), f"{self._stem(r)}.csv", "text/csv; charset=utf-8"
        if fmt == "parquet":
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            return buf.getvalue(), f"{self._stem(r)}.parquet", "application/vnd.apache.parquet"
        raise ValueError("format must be csv, parquet or npz")

    def export_sbml(self, key, scenario) -> tuple[bytes, str, str]:
        """The SBML model of a scenario as simulated: structure, parameter values, timed changes as events; checked
        with libSBML (errors refuse the export)."""
        r = self._result(key)
        if scenario not in r["perturbations"]:
            raise KeyError(f"no scenario {scenario!r}")
        text = scenario_sbml(r["model"], r["perturbations"][scenario], r["meta"], scenario)
        return text.encode(), f"{self._stem(r, scenario)}.xml", "application/xml"

    def export_figure(self, req: dict) -> tuple[bytes, str, str]:
        r = self._result(req.get("key"))
        fmt = req.get("fmt", "png")
        if fmt not in ("png", "pdf"):
            raise ValueError("format must be png or pdf")
        data = figure(self, r, req, fmt)
        return data, f"{self._stem(r)}_{_slug(req.get('panel', 'plot'), 12)}.{fmt}", \
            "image/png" if fmt == "png" else "application/pdf"


def _pad8(b: bytes, fill: bytes = b"\0") -> bytes:
    return b + fill * (-len(b) % 8)


def _band(arr, r, scenario, vi, q):
    if q == "fold_change":
        v0 = float(r["values"][r["scenarios"].index(scenario)][int(r["fc_index"][vi]), vi])
        return arr / (v0 if abs(v0) > 1e-12 else np.nan)
    return arr


def _warm_matplotlib() -> None:
    """Import Matplotlib once in the background (several seconds the first time)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401
        from matplotlib.figure import Figure  # noqa: F401
    except Exception:  # noqa: BLE001, S110 - only a head start
        pass


def _warm(path: Path) -> None:
    """Compile the fitted model once in the background when a run is opened: sbmlsim keeps compiled models, so the
    first simulation does not wait for the compilation (about a minute for a model of a few hundred states)."""
    try:
        from sbmlsim.simulator import Simulator

        from phoskintime.networkmodel.sim.run import TOLERANCES

        s = Simulator()
        s.set_integrator_settings(**TOLERANCES)
        s.load(path)
    except Exception:  # noqa: BLE001, S110 - only a head start; the simulation compiles it again if needed
        pass


def _baseline_times(run_dir: Path) -> dict:
    """The run's baseline times per layer (``model_spec/spec.json``), {} when not recorded."""
    try:
        spec = json.loads((Path(run_dir) / "model_spec" / "spec.json").read_text(encoding="utf-8"))
        return dict((spec.get("settings") or {}).get("baseline_times") or {})
    except (OSError, ValueError):
        return {}


def _family(run_dir: Path, model) -> str:
    try:
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        fam = (meta.get("effective_settings") or {}).get("model")
        if fam:
            return str(fam)
    except (OSError, ValueError):
        pass
    import libsbml
    m = libsbml.readSBMLFromString(model.sbml).getModel()
    return (m.getId() if m else "model").removeprefix("phoskintime_")


def observed_points(run_dir, variables) -> dict:
    """Observed fold changes of the run (``observations_scaled/``) for ``R_``, ``Ptotal_`` and ``X_`` variables."""
    out = {}
    folder = Path(run_dir) / "observations_scaled"
    stamp = tuple(f.stat().st_mtime_ns if f.is_file() else 0 for f in (folder / f"{n}.csv" for n in ("rna", "protein", "phospho")))
    tables = _observed_tables(str(folder), stamp)
    for v in variables:
        head, _, rest = v.partition("_")
        if head == "R" and "rna" in tables:
            d = tables["rna"][tables["rna"]["protein"].astype(str) == rest]
        elif head == "Ptotal" and "protein" in tables:
            d = tables["protein"][tables["protein"]["protein"].astype(str) == rest]
        elif head == "X" and "phospho" in tables:
            p = tables["phospho"]
            d = p[(p["protein"].astype(str) + "_" + p["psite"].astype(str)) == rest]
        else:
            continue
        if len(d):
            d = d.sort_values("time")
            out[v] = {"time": _clean(d["time"]), "fc": _clean(d["fc"])}
    return out


# ---------------------------------------------------------------------------------------------------- SBML

def scenario_sbml(model, perturbations, meta: dict, scenario: str) -> str:
    """The scenario's SBML: ``apply_structure``, then the initial parameter changes as values and the timed changes as
    events (trigger ``time >= t``, persistent, no delay); libSBML consistency errors raise ``ValueError``."""
    import libsbml

    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes

    doc = libsbml.readSBMLFromString(apply_structure(model, perturbations))
    m = doc.getModel()
    before, timed = parameter_changes(model, perturbations)
    for pid, val in before.items():
        m.getParameter(pid).setValue(float(val))
    for k, (t, changes) in enumerate(timed):
        ev = m.createEvent()
        ev.setId(f"explorer_change_{k}")
        ev.setUseValuesFromTriggerTime(True)
        trig = ev.createTrigger()
        trig.setInitialValue(False)
        trig.setPersistent(True)
        trig.setMath(libsbml.parseL3FormulaWithModel(f"time >= {float(t)!r} min", m))
        for pid, val in changes.items():
            p = m.getParameter(pid)
            p.setConstant(False)
            ea = ev.createEventAssignment()
            ea.setVariable(pid)
            unit = p.getUnits() or "dimensionless"
            ea.setMath(libsbml.parseL3FormulaWithModel(f"{float(val)!r} {unit}", m))
    m.setId(_slug(f"{m.getId()}_{scenario}", 60).replace("-", "_").replace(".", "_").replace("+", "_"))
    note = (f"<body xmlns=\"http://www.w3.org/1999/xhtml\"><p>PhosKinTime Explorer: run {meta['run']}, scenario "
            f"{scenario} ({meta['description']}); fitted model sha256 {meta['model_sha256']}; {meta['created']}.</p></body>")
    m.appendNotes(note)
    from sbmlutils.validation import ValidationOptions, validate_doc

    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):  # sbmlutils prints a one-line report
        result = validate_doc(doc, options=ValidationOptions(log_errors=False, modeling_practice=False),
                              title=scenario)
    if not result.is_valid():
        errors = [doc.getError(i).getMessage().strip() for i in range(doc.getNumErrors())
                  if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR]
        raise ValueError(f"the scenario's SBML is not valid (sbmlutils: {result.error_count} error(s)): "
                         f"{(errors or ['see sbmlutils'])[0][:300]}")
    return libsbml.writeSBMLToString(doc)


# -------------------------------------------------------------------------------------------------- figures

def figure(explorer, r: dict, req: dict, fmt: str) -> bytes:
    """A panel as PNG (300 dpi) or PDF in the CBC 2026 style, with the view of the page (scales, ranges)."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panel = req.get("panel", "trajectories")
    q = req.get("quantity", "value")
    with matplotlib.rc_context(STYLE):
        if panel == "trajectories":
            idx = {v: i for i, v in enumerate(r["variables"])}
            variables = [v for v in req.get("vars") or [] if v in idx][:12]
            if not variables:
                raise ValueError("choose at least one variable")
            scen = [s for s in req.get("scenarios") or [] if s in r["scenarios"] and s != "baseline"]
            fig = Figure(figsize=(6.2, 2.9 * len(variables)), layout="constrained")
            axs = fig.subplots(len(variables), 1, sharex=True, squeeze=False)[:, 0]
            xl = req.get("xlim") or [None, None]
            plots = explorer.plot_data(req.get("key"), variables, q, scen, xl[0], xl[1], px=1500,
                                       observed=bool(req.get("observed")))
            for ax, p in zip(axs, plots):
                t = p["time"]
                ax.plot(*_xy(t, p["series"]["baseline"], req), color=BASELINE_COLOR, lw=1.4, ls="--",
                        label="baseline (fitted)")
                for k, s in enumerate(x for x in p["series"] if x != "baseline"):
                    c = SERIES_COLORS[k % len(SERIES_COLORS)]
                    ax.plot(*_xy(t, p["series"][s], req), color=c, lw=1.7, label=scenario_label(s))
                    if s in p["bands"]:
                        hi, lo = p["bands"][s]
                        tt, lo2 = _xy(t, lo, req)
                        ax.fill_between(tt, lo2, _xy(t, hi, req)[1], color=c, alpha=.2, lw=0)
                if p["observed"]:
                    ax.scatter(*_xy(np.asarray(p["observed"]["time"], float), np.asarray(p["observed"]["fc"], float), req),
                               color="#222222", s=18, zorder=4, label="observed")
                ax.set_title(f"{p['label']} · {r['meta'].get('abbr', '')}", loc="left", weight="bold")
                ax.set_ylabel(QUANTITY_LABELS[q])
                _axes(ax, req, t)
            axs[-1].set_xlabel(_xlabel(req))
            axs[0].legend(frameon=False, fontsize=8, loc="best")
        elif panel == "delta":
            imp = explorer.impact(req.get("key"), req.get("scenario"), req.get("modality", "mrna"))
            t = r["time"]
            fig = Figure(figsize=(7.2, 4.4), layout="constrained")
            ax = fig.subplots()
            top = set(imp["delta"])  # the 15 strongest, as on the page
            k = 0
            for g, d in imp["delta_full"].items():
                d = np.asarray(d, dtype=float)
                if g in top:
                    ax.plot(*_xy(t, d, req), color=SERIES_COLORS[k % len(SERIES_COLORS)], lw=1.6, label=g)
                    k += 1
                else:
                    ax.plot(*_xy(t, d, req), color=BASELINE_COLOR, lw=.7, alpha=.3)
            ax.axhline(0, color=".6", lw=.6)
            ax.set_ylabel(f"Δ {'mRNA' if imp['modality'] == 'mrna' else 'protein'} (perturbed − baseline)")
            ax.set_xlabel(_xlabel(req))
            ax.set_title(f"Change over time · {imp['scenario']}", loc="left", weight="bold")
            _axes(ax, req, t)
            ax.legend(frameon=False, fontsize=7, ncol=3, loc="best")
        elif panel == "impact":
            imp = explorer.impact(req.get("key"), req.get("scenario"), req.get("modality", "mrna"))
            rows = [x for x in imp["rows"] if x["log2_end"] is not None and x["area"] is not None]
            fig = Figure(figsize=(6.4, 5.0), layout="constrained")
            ax = fig.subplots()
            x = np.array([x["log2_end"] for x in rows], float)
            y = np.array([x["area"] for x in rows], float)
            lim = float(np.nanmax(np.abs(x))) if x.size and np.nanmax(np.abs(x)) > 0 else 1.0
            sc = ax.scatter(x, y, c=x, cmap="RdBu_r", vmin=-lim, vmax=lim, s=26, edgecolors="none")
            for row in rows[:15]:
                ax.annotate(row["gene"], (row["log2_end"], row["area"]), xytext=(4, 3), textcoords="offset points",
                            fontsize=8)
            ax.axvline(0, color=".6", lw=.6)
            ax.set_xlabel("log₂(perturbed / baseline) at the end time")
            ax.set_ylabel("Area of |Δ| over time")
            ax.set_title(f"Impact · {imp['scenario']} · {imp['modality']}", loc="left", weight="bold")
            fig.colorbar(sc, ax=ax, shrink=.8, label="log₂ ratio")
            _axes(ax, {**req, "xscale": "linear"}, None)
        else:
            raise ValueError("panel must be trajectories, delta or impact")
        fig.text(0.01, 0, _caption(r), fontsize=7, color="#555555", ha="left", va="top")
        buf = io.BytesIO()
        FigureCanvasAgg(fig)
        fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight", pad_inches=.08)
    return buf.getvalue()


@lru_cache(maxsize=4)
def _observed_tables(folder: str, stamp: tuple) -> dict:
    """The run's observation tables, read once per folder and file times (``stamp``)."""
    tables = {}
    for name in ("rna", "protein", "phospho"):
        f = Path(folder) / f"{name}.csv"
        if f.is_file():
            tables[name] = pd.read_csv(f)
    return tables


def _run_dir(explorer, r):
    """The run folder of a result (its model in the model cache)."""
    with explorer._model_lock:
        for run_dir, model, _ in explorer._models.values():
            if model.sha256 == r["meta"]["model_sha256"]:
                return run_dir
    return None


def _elements(r: dict) -> int:
    """Values a result holds: its trajectories (both grids) and its band quantiles."""
    bands = r.get("bands") or {}
    fine = sum(a.size for a in (r.get("fine") or {}).get("values", {}).values())
    return int(r["values"].size + fine + sum(a.size for b in bands.values() for a in b.values()))


def _xy(t, y, req):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if req.get("xscale") == "log":
        keep = t > 0
        return t[keep], y[keep]
    return t, y


def _xlabel(req) -> str:
    return "Time (min, t = 0 not shown)" if req.get("xscale") == "log" else "Time (min)"


def _axes(ax, req, t):
    xs, ys = req.get("xscale", "linear"), req.get("yscale", "linear")
    if t is not None:
        if xs == "log":
            ax.set_xscale("log")
        elif xs == "symlog":
            pos = np.asarray(t, float)[np.asarray(t, float) > 0]
            ax.set_xscale("symlog", linthresh=float(pos.min()) if pos.size else 1.0)
    if ys == "log":
        ax.set_yscale("log")
    elif ys == "symlog":
        lo, hi = ax.get_ylim()
        ax.set_yscale("symlog", linthresh=max(1e-3 * max(abs(lo), abs(hi)), 1e-12))
    for lim, setter in ((req.get("xlim"), ax.set_xlim), (req.get("ylim"), ax.set_ylim)):
        if lim and len(lim) == 2 and all(v is not None for v in lim):
            setter(float(lim[0]), float(lim[1]))
    ax.grid(axis="y", alpha=.2)
    ax.minorticks_off()


def _caption(r) -> str:
    from phoskintime.common.results import package_version
    from phoskintime.networkmodel.sim.run import TOLERANCES

    m = r["meta"]
    return (f"Run {m['run']} · {m['family']} · model sha256 {m['model_sha256'][:12]} · PhosKinTime "
            f"{package_version() or ''} · {m['created'][:10]}\n{m.get('abbr_long', m['description'])[:170]} · sbmlsim rtol "
            f"{TOLERANCES['relative_tolerance']:g}, atol {TOLERANCES['absolute_tolerance']:g}")
