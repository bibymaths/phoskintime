"""Declarative prior architecture for networkmodel (PRIOR-A, Phase MX M0.3).

Three roles are kept apart:
- the objective prior: this module, specified in a priors file ([networkmodel] prior_file) and resolved at run time
  into one row per fitted parameter (priors_resolved.csv);
- initialisation: the existing log-uniform multistart inside the bounds, recorded as the file's [initialization]
  section (descriptive; it does not drive the starts);
- bounds: unchanged (networkmodel.utils / config); the prior is validated against them.

Priors file schema (TOML):

    [global]
    mode = "penalty" | "likelihood" | "none"
    strength = <number> | "regularization_lambda"     # the config's lambda_prior
    aggregation = "mean" | "sum"                       # penalty mode: mean or sum over the fitted parameters
    source = "..."                                     # required

    [initialization]                                   # recorded only
    family = "log_uniform"; within = "bounds"; source = "..."

    [group.<group>]                                    # group: c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale
    family = "normal" | "lognormal" | "halfnormal" | "flat" | "hierarchical_lognormal"
    center = <number> | "design_geomean" | "kinopt_beta"
    center_floor = <number>; center_fallback = <number>   # kinopt_beta only (floor, value when a kinase has none)
    width = <number> | "design_range/4"                # sd on the family's scale (sd_log for log scale)
    scale = "linear" | "log"
    pooling = "none" | "fixed_tau"                     # c_k: ln c_k ~ N(mu, tau²), mu fitted, tau fixed (key tau)
    hyper_width = <number>                             # hierarchical_lognormal: sd_log of the group mean about center
    source = "..."                                     # required: where the value comes from
    waiver = "..."                                     # allows < 95 % prior mass inside the bounds (reason)

    [entity."<group>:<entity>"]                        # overrides for one parameter (same keys)

Per parameter the family gives a standardized residual r:
    normal:      r = (s(θ) − s(c)) / w,  s = identity (scale "linear") or ln (scale "log")
    lognormal:   r = (ln θ − ln c) / w
    halfnormal:  r = θ / w
    flat:        no residual
    hierarchical_lognormal: r_i = (ln θ_i − m) / w for the group's entities, m = mean_i ln θ_i, plus one group
                 residual (m − mean_i ln c_i) / hyper_width.
Objective term:
    penalty:     strength · Σ r² / n   (aggregation "mean", n = number of fitted parameters) or strength · Σ r²
    likelihood:  −Σ log p(θ_i) with the families' normalized densities at widths w / sqrt(strength) (strength =
                 precision multiplier, pseudo-observations; lognormal includes the 1/θ Jacobian)
    none:        no term (the data-only objective).
The legacy prior (priors_legacy.toml) is family "normal", scale "linear", width 1, aggregation "mean",
strength = regularization_lambda: strength · mean((θ − default)²), exactly the objective before PRIOR-A.
"""
from __future__ import annotations

import csv
import hashlib
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GROUPS = ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale")
FAMILIES = ("normal", "lognormal", "halfnormal", "flat", "hierarchical_lognormal")
MODES = ("penalty", "likelihood", "none")
GLOBAL_KEYS = {"mode", "strength", "aggregation", "source", "pseudo_observations", "noise_var"}
INIT_KEYS = {"family", "within", "source", "n_starts"}
ENTRY_KEYS = {"family", "center", "center_floor", "center_fallback", "width", "scale", "pooling", "hyper_width",
              "tau", "mu_width",
              "source", "waiver"}
MIN_MASS = 0.95
POOLING_NOTE = ("pooling fixed_tau (owner pooling decisions): ln c_k ~ N(mu, tau^2), mu fitted on the tail of theta, "
                "tau fixed by the priors file; fixed c_k are not pooled")
POOLING_MODES = ("none", "fixed_tau")
REMOVED_POOLING = ("partial", "partial_estimated_tau")  # joint-MAP tau estimation: removed (POOLING_GENERAL 1)
FALLBACK_NOTE = "KinOpt β ≤ 0: not usable as centre"
OUTSIDE_NOTE = "KinOpt β outside the design box: not usable as centre"  # review M4 (positive β beyond the bounds)
RESOLVED_COLUMNS = ("parameter", "group", "entity", "family", "center", "width", "scale", "pooling", "hyper_width",
                    "source", "center_spec", "width_spec", "waiver", "mass_inside_bounds", "lower", "upper", "fixed")


class PriorSpecError(ValueError):
    """A priors file that does not validate."""


def parse_parameter_name(name: str) -> tuple[str, str]:
    """'A_i[ABL2]' -> ('A_i', 'ABL2'); 'tf_scale' -> ('tf_scale', '')."""
    if "[" in name and name.endswith("]"):
        g, e = name[:-1].split("[", 1)
        return g, e
    return name, ""


def load_spec(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Priors file {p} not found ([networkmodel] prior_file).")
    with p.open("rb") as fh:
        spec = tomllib.load(fh)
    unknown = set(spec) - {"global", "initialization", "group", "entity"}
    if unknown:
        raise PriorSpecError(f"{p}: unknown top-level keys {sorted(unknown)}")
    g = spec.get("global") or {}
    bad = set(g) - GLOBAL_KEYS
    if bad:
        raise PriorSpecError(f"{p} [global]: unknown keys {sorted(bad)}")
    if g.get("mode") not in MODES:
        raise PriorSpecError(f"{p} [global] mode must be one of {MODES}, got {g.get('mode')!r}")
    if not g.get("source"):
        raise PriorSpecError(f"{p} [global]: 'source' is required")
    if g.get("aggregation", "sum") not in ("mean", "sum"):
        raise PriorSpecError(f"{p} [global] aggregation must be 'mean' or 'sum'")
    bad = set(spec.get("initialization") or {}) - INIT_KEYS
    if bad:
        raise PriorSpecError(f"{p} [initialization]: unknown keys {sorted(bad)}")
    for name, entry in (spec.get("group") or {}).items():
        if name not in GROUPS:
            raise PriorSpecError(f"{p}: unknown group {name!r} (groups: {GROUPS})")
        _check_entry(p, f"group.{name}", entry)
    for name, entry in (spec.get("entity") or {}).items():
        if name != "tf_scale" and (":" not in name or name.split(":", 1)[0] not in GROUPS):
            raise PriorSpecError(f"{p}: entity key {name!r} must be '<group>:<entity>' (or 'tf_scale')")
        _check_entry(p, f"entity.{name}", entry)
    return spec


def _check_entry(p, where, entry):
    bad = set(entry) - ENTRY_KEYS
    if bad:
        raise PriorSpecError(f"{p} [{where}]: unknown keys {sorted(bad)}")
    if "family" in entry and entry["family"] not in FAMILIES:
        raise PriorSpecError(f"{p} [{where}]: family must be one of {FAMILIES}, got {entry['family']!r}")
    if "scale" in entry and entry["scale"] not in ("linear", "log"):
        raise PriorSpecError(f"{p} [{where}]: scale must be 'linear' or 'log'")


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _mass_inside(family, scale, c, w, lo, hi):
    if family == "flat":
        return 1.0
    if family == "halfnormal":
        return 2.0 * (_phi(hi / w) - _phi(lo / w))
    if family in ("lognormal", "hierarchical_lognormal") or scale == "log":
        return _phi((math.log(hi) - math.log(c)) / w) - _phi((math.log(lo) - math.log(c)) / w)
    return _phi((hi - c) / w) - _phi((lo - c) / w)


def resolve(spec: dict, parameter_names, lower, upper, *, fixed=None, kinopt_beta=None, regularization_lambda=None,
            pseudo_observation_weight=None, spec_path=None, calibration=None) -> "Prior":
    """Resolve a validated spec into a per-parameter Prior. ``lower``/``upper``: physical design bounds per parameter
    (before any fixing); ``fixed``: boolean mask of parameters held fixed (kept in the term, not validated)."""
    g = spec["global"]
    mode = g["mode"]
    strength = g.get("strength", 1.0)
    if strength == "regularization_lambda":
        if regularization_lambda is None:
            raise PriorSpecError("strength = 'regularization_lambda' needs the config's lambda_prior")
        strength = float(regularization_lambda)
    elif strength == "pseudo_observation":
        if pseudo_observation_weight is None:
            raise PriorSpecError("strength = 'pseudo_observation' needs the run's pseudo_observation_weight "
                                 "(networkmodel.priors.pseudo_observation_weight)")
        strength = float(g.get("pseudo_observations", 1.0)) * float(pseudo_observation_weight)
    strength = float(strength)
    if mode != "none" and not strength >= 0.0:
        raise PriorSpecError(f"strength must be >= 0, got {strength}")
    groups, entities = spec.get("group") or {}, spec.get("entity") or {}
    used_entities = set()
    rows = []
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    fixed_mask = np.zeros(len(parameter_names), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    for k, name in enumerate(parameter_names):
        grp, ent = parse_parameter_name(str(name))
        if grp not in GROUPS:
            raise PriorSpecError(f"Parameter {name!r} belongs to no known group")
        key = f"{grp}:{ent}" if ent else grp
        entry = dict(groups.get(grp, {}))
        if key in entities:
            entry.update(entities[key])
            used_entities.add(key)
        if mode == "none":
            entry = {"family": "flat", "source": entry.get("source") or g["source"]}
        if "family" not in entry:
            raise PriorSpecError(f"Parameter {name!r} is not covered by the priors file (no group.{grp} or entity)")
        fam = entry["family"]
        if not entry.get("source"):
            raise PriorSpecError(f"Parameter {name!r}: 'source' is required")
        lo, hi = float(lower[k]), float(upper[k])
        fixed = bool(fixed_mask[k])
        scale = entry.get("scale", "log" if fam in ("lognormal", "hierarchical_lognormal") else "linear")
        if fam in ("lognormal", "hierarchical_lognormal") and scale != "log":
            raise PriorSpecError(f"Parameter {name!r}: family {fam} is on the log scale")
        c = w = float("nan")
        cspec, wspec = entry.get("center"), entry.get("width")
        note = None
        if fam != "flat":
            c, note = _resolve_center(name, grp, ent, entry, lo, hi, kinopt_beta, fam)
            w = _resolve_width(name, entry, lo, hi, scale)
            if not (w > 0.0 and math.isfinite(w)):
                raise PriorSpecError(f"Parameter {name!r}: width must be > 0, got {w}")
            if fixed:
                pass  # fixed parameter (lower == upper, e.g. no data influence): kept in the term, not validated
            elif fam != "halfnormal" and not (lo <= c <= hi):
                raise PriorSpecError(f"Parameter {name!r}: centre {c:.6g} outside the bounds [{lo:.6g}, {hi:.6g}]")
        pooling = entry.get("pooling", "group_mean" if fam == "hierarchical_lognormal" else "none")
        if pooling in REMOVED_POOLING:
            raise PriorSpecError(
                f"Parameter {name!r}: pooling = {pooling!r} (tau estimated jointly with the group members under MAP) "
                "was removed: it collapses tau to its lower bound. Use 'fixed_tau', or 'empirical_bayes' (mu and tau "
                "from a Laplace-approximate marginal likelihood; POOLING_GENERAL).")
        if pooling == "empirical_bayes":
            raise PriorSpecError(f"Parameter {name!r}: pooling = 'empirical_bayes' is not implemented yet "
                                 "(POOLING_GENERAL, after T1.1); use 'none' or 'fixed_tau'")
        if pooling not in POOLING_MODES + ("group_mean",):
            raise PriorSpecError(f"Parameter {name!r}: pooling must be one of {POOLING_MODES}, got {pooling!r}")
        partial = pooling == "fixed_tau" and fam == "lognormal"
        if pooling == "fixed_tau" and not partial:
            raise PriorSpecError(f"Parameter {name!r}: pooling = 'fixed_tau' needs family 'lognormal'")
        if partial and grp != "c_k":
            raise PriorSpecError(f"Parameter {name!r}: pooling = 'fixed_tau' is implemented for c_k only so far "
                                 "(other groups: POOLING_GENERAL)")
        hw = float(entry.get("hyper_width", float("nan")))
        if fam == "hierarchical_lognormal" and not (hw > 0.0):
            raise PriorSpecError(f"Parameter {name!r}: hierarchical_lognormal needs hyper_width > 0")
        mass = float("nan") if (fixed or partial) else _mass_inside(fam, scale, c, w, lo, hi)
        if not (fixed or partial) and mass < MIN_MASS and not entry.get("waiver"):
            raise PriorSpecError(f"Parameter {name!r}: only {mass:.3f} of the prior mass inside the bounds "
                                 f"[{lo:.6g}, {hi:.6g}] (< {MIN_MASS}); add a waiver with a reason or widen/move it")
        rows.append({"parameter": str(name), "group": grp, "entity": ent, "family": fam, "center": c, "width": w,
                     "scale": scale, "pooling": pooling,
                     "hyper_width": hw, "source": (f"{note}; " if note else "") + str(entry["source"]),
                     "center_spec": "" if cspec is None else str(cspec), "width_spec": "" if wspec is None else str(wspec),
                     "waiver": str(entry.get("waiver", "")), "mass_inside_bounds": mass, "lower": lo, "upper": hi,
                     "fixed": fixed})
    unused = sorted(set(entities) - used_entities)
    if unused:
        raise PriorSpecError(f"Priors file names entities that are not fitted parameters: {unused[:5]}")
    hyper = _pooling_hyper_rows(rows, groups.get("c_k", {})) if mode != "none" else []
    return Prior(rows=rows, mode=mode, strength=strength, aggregation=g.get("aggregation", "sum"),
                 source=str(g["source"]), initialization=dict(spec.get("initialization") or {}),
                 spec_path=None if spec_path is None else str(spec_path), hyper_rows=hyper,
                 calibration=dict(calibration or {}))


def _pooling_hyper_rows(rows, entry):
    """Hyperparameter row of c_k pooling = "fixed_tau": mu (row 'center' = mu0 = mean ln design middle of the pooled
    c_k, in ln units; 'width' = the hyperprior sd s_mu, default the mean c_k sd_log; 'hyper_width' = the FIXED tau,
    default 1.0; bounds = the physical box of exp(mu)). Fitted physical coordinate: exp(mu)."""
    pooled = [r for r in rows if r["pooling"] == "fixed_tau" and r["family"] == "lognormal" and not r["fixed"]]
    if not pooled:
        return []
    sbar = float(np.mean([r["width"] for r in pooled]))
    mu0 = float(np.mean([0.5 * (math.log(r["lower"]) + math.log(r["upper"])) for r in pooled]))
    s_mu = float(entry.get("mu_width", sbar))
    tau = float(entry.get("tau", 1.0))
    if not (tau > 0.0 and s_mu > 0.0):
        raise PriorSpecError("c_k pooling fixed_tau: need tau > 0 and mu_width > 0")
    lo = float(min(r["lower"] for r in pooled))
    hi = float(max(r["upper"] for r in pooled))
    return [{"group": "c_k_hyper", "pooling": "fixed_tau", "hyper_width": tau, "waiver": "",
             "mass_inside_bounds": float("nan"), "fixed": False, "center_spec": "design_middle",
             "width_spec": "mu_width" if "mu_width" in entry else "mean c_k width",
             "parameter": "c_k_hyper[mu]", "entity": "mu", "family": "hyper_normal", "center": mu0, "width": s_mu,
             "scale": "log", "lower": lo, "upper": hi,
             "source": f"{POOLING_NOTE}; mu ~ N(mean ln design middle = {mu0:.6g}, sd_log = {s_mu:.6g}); tau = "
                       f"{tau:g} fixed; fitted coordinate exp(mu) in the c_k design box [{lo:.6g}, {hi:.6g}]"}]


MODALITIES = ("protein", "mrna", "phospho")
NOISE_VAR_RULES = ("design_delta", "pilot")


def resolve_noise_var(spec, delta=None) -> dict:
    """The residual-variance scale per modality behind one pseudo-observation (owner DECISIONS_S2 item 2).
    [global] noise_var = "design_delta" (default): delta² on the fitted fold-change scale for every modality, delta =
    the design-bound relative noise (networkmodel.utils.DESIGN_DELTA_ASSUMED = 0.1 unless replicate-derived);
    "pilot": sigma²-hat = RSS / n_eff per modality from one prior-off fit of the run (values filled in by the runner,
    see noise_var_from_pilot); a table {protein, mrna, phospho}: explicit values.
    Returns {"rule", "values" (None for pilot until the fit), "delta" (design_delta only)}."""
    from networkmodel.utils import DESIGN_DELTA_ASSUMED

    nv = (spec.get("global") or {}).get("noise_var", "design_delta")
    if isinstance(nv, dict):
        bad = set(nv) - set(MODALITIES)
        if bad or not all(float(v) > 0.0 for v in nv.values()):
            raise PriorSpecError(f"noise_var table: keys from {MODALITIES} with positive values, got {nv}")
        return {"rule": "table", "values": {m: float(v) for m, v in nv.items()}, "delta": None}
    if nv == "design_delta":
        d = float(DESIGN_DELTA_ASSUMED if delta is None else delta)
        return {"rule": "design_delta", "values": {m: d * d for m in MODALITIES}, "delta": d}
    if nv == "pilot":
        return {"rule": "pilot", "values": None, "delta": None}
    raise PriorSpecError(f"[global] noise_var must be one of {NOISE_VAR_RULES} or a table, got {nv!r}")


def noise_var_from_pilot(loss_terms, weight_sums, n_eff) -> dict:
    """sigma²-hat per modality from a prior-off pilot fit: RSS_m / n_eff_m with RSS_m = loss_m · Σw_m (loss_m = the
    weighted mean squared residual of the data term); modalities with n_eff_m = 0 are left out."""
    out = {}
    for m in MODALITIES:
        if m in loss_terms and int(n_eff.get(m, 0)) > 0:
            out[m] = float(loss_terms[m]) * float(weight_sums[m]) / float(n_eff[m])
    return out


def pseudo_observation_weight(noise_var, n_obs, lambdas=None) -> float:
    """Objective weight of ONE pseudo-observation (owner DECISIONS_S2 item 2):
    kappa_1 = mean over modalities with data (N_m > 0) and lambda_m > 0 of lambda_m · noise_var_m / N_m.
    The data term is Σ_m lambda_m (1/N_m) Σ e²; read as a Gaussian likelihood with variance noise_var_m, one
    observation's −log-likelihood unit e²/(2 noise_var_m) weighs 2 lambda_m noise_var_m / N_m in objective units, and a
    pseudo-observation adds r²/2, i.e. kappa_1 r²."""
    lambdas = lambdas or {}
    terms = [float(lambdas.get(m, 1.0)) * float(noise_var[m]) / float(n) for m, n in n_obs.items()
             if n and m in noise_var and float(lambdas.get(m, 1.0)) > 0.0]
    if not terms:
        raise PriorSpecError("pseudo_observation_weight: no modality with data, lambda > 0 and a noise_var value")
    return float(sum(terms) / len(terms))


def _resolve_center(name, grp, ent, entry, lo, hi, kinopt_beta, fam):
    """(centre, note). kinopt_beta: β when β > 0 (or floored by center_floor, the legacy rule); when β ≤ 0 (without a
    floor) or missing, center_fallback: a number, or "design_geomean" (note FALLBACK_NOTE, owner DECISIONS_M2 1)."""
    c = entry.get("center", 0.0 if fam == "halfnormal" else None)
    if c is None:
        raise PriorSpecError(f"Parameter {name!r}: 'center' is required for family {fam}")
    if isinstance(c, (int, float)) and not isinstance(c, bool):
        return float(c), None
    if c == "design_geomean":
        return math.sqrt(lo * hi), None
    if c == "kinopt_beta":
        if grp != "c_k":
            raise PriorSpecError(f"Parameter {name!r}: center 'kinopt_beta' applies to c_k only")
        beta = (kinopt_beta or {}).get(ent)
        fb = entry.get("center_fallback")
        if fb == "design_geomean":
            if beta is not None and float(beta) > 0.0:
                if lo <= float(beta) <= hi:
                    return float(beta), f"KinOpt β = {float(beta):.6g}"
                return math.sqrt(lo * hi), (f"{OUTSIDE_NOTE} (β = {float(beta):.6g}, box [{lo:.6g}, {hi:.6g}]); "
                                            "design-range geometric middle")
            why = FALLBACK_NOTE + ("" if beta is not None else " (no KinOpt β)")
            return math.sqrt(lo * hi), f"{why}; design-range geometric middle"
        val = float(float("nan") if fb is None else fb) if beta is None else float(beta)
        if not math.isfinite(val):
            raise PriorSpecError(f"Parameter {name!r}: no KinOpt beta and no center_fallback")
        if "center_floor" in entry:
            val = max(float(entry["center_floor"]), val)
        return val, None
    raise PriorSpecError(f"Parameter {name!r}: unknown center resolver {c!r}")


def _resolve_width(name, entry, lo, hi, scale):
    w = entry.get("width")
    if isinstance(w, (int, float)) and not isinstance(w, bool):
        return float(w)
    if w == "design_range/4":
        return (math.log(hi) - math.log(lo)) / 4.0 if scale == "log" else (hi - lo) / 4.0
    raise PriorSpecError(f"Parameter {name!r}: width must be a number or 'design_range/4', got {w!r}")


@dataclass
class Prior:
    """Resolved prior, one row per fitted parameter (in parameter-vector order)."""
    rows: list
    mode: str
    strength: float
    aggregation: str
    source: str
    initialization: dict
    spec_path: str | None = None
    hyper_rows: list = field(default_factory=list)
    calibration: dict = field(default_factory=dict)  # noise_var rule/values, kappa_1, n_obs, lambdas (DECISIONS_S2 2)

    @property
    def n(self) -> int:
        return len(self.rows)

    @property
    def n_hyper(self) -> int:
        """Number of fitted prior hyperparameters (on the tail of θ; c_k pooling fixed_tau: exp(mu))."""
        return len(self.hyper_rows)

    def hyper_init(self):
        """Physical start value of the hyperparameter: exp(mu0), clipped into its bounds."""
        if not self.hyper_rows:
            return np.zeros(0)
        (mu,) = self.hyper_rows
        return np.asarray([min(max(math.exp(mu["center"]), mu["lower"]), mu["upper"])], dtype=np.float64)

    def hyper_bounds(self):
        return (np.asarray([h["lower"] for h in self.hyper_rows], dtype=np.float64),
                np.asarray([h["upper"] for h in self.hyper_rows], dtype=np.float64))

    def fallback_entities(self):
        """Parameters whose centre is the design-middle fallback (KinOpt β ≤ 0 or missing)."""
        return [r["parameter"] for r in self.rows if str(r["source"]).startswith((FALLBACK_NOTE, OUTSIDE_NOTE))]

    def without_term(self) -> "Prior":
        """Same layout (incl. hyperparameters), no prior term: the data-only objective of a run with this prior."""
        return Prior(rows=self.rows, mode="none", strength=self.strength, aggregation=self.aggregation,
                     source=self.source, initialization=self.initialization, spec_path=self.spec_path,
                     hyper_rows=self.hyper_rows)

    @property
    def active(self) -> bool:
        return self.mode != "none" and self.strength != 0.0 and any(r["family"] != "flat" for r in self.rows)

    def _groups(self):
        """Static index sets per (family, scale); hierarchical per parameter group."""
        out = {}
        for k, r in enumerate(self.rows):
            fam = r["family"]
            if r.get("pooling") == "fixed_tau" and fam == "lognormal":
                continue  # pooled c_k: their term comes from _pooled() with the fitted mu
            key = (fam, r["scale"], r["group"] if fam == "hierarchical_lognormal" else "")
            out.setdefault(key, []).append(k)
        return out

    def residuals(self, theta_physical, xp=None):
        """Standardized residuals r (one per non-flat parameter, plus one per hierarchical group)."""
        import jax.numpy as jnp

        xp = jnp if xp is None else xp
        th = xp.asarray(theta_physical)
        parts = []
        for (fam, scale, _grp), ks in self._groups().items():
            if fam == "flat":
                continue
            full = ks == list(range(self.n))
            x = th if full else th[np.asarray(ks)]
            c = np.asarray([self.rows[k]["center"] for k in ks], dtype=np.float64)
            w = np.asarray([self.rows[k]["width"] for k in ks], dtype=np.float64)
            if fam == "halfnormal":
                d = x
            elif fam == "normal" and scale == "linear":
                d = x - c
            elif fam == "hierarchical_lognormal":
                lx = xp.log(x)
                m = xp.mean(lx)
                d = lx - m
                hw = float(self.rows[ks[0]]["hyper_width"])
                parts.append(xp.reshape((m - float(np.mean(np.log(c)))) / hw, (1,)))
            else:  # lognormal, or normal on the log scale
                d = xp.log(x) - np.log(c)
            parts.append(d if np.all(w == 1.0) else d / w)
        if not parts:
            return xp.zeros((0,), dtype=th.dtype)
        return parts[0] if len(parts) == 1 else xp.concatenate(parts)

    def neg_log_density(self, theta_physical, xp=None, strength=1.0):
        """−Σ log p(θ_i) with normalized family densities whose widths are w/sqrt(strength) (strength = precision
        multiplier, i.e. pseudo-observations); flat: 0; lognormal and hierarchical include the 1/θ Jacobian."""
        import jax.numpy as jnp

        xp = jnp if xp is None else xp
        if self.n_hyper:
            raise NotImplementedError("mode 'likelihood' with c_k pooling is not implemented")
        th = xp.asarray(theta_physical)
        r = self.residuals(th, xp=xp)
        total = 0.5 * float(strength) * xp.sum(r * r)
        const = 0.0
        jac = []
        ls = 0.5 * math.log(float(strength))
        for (fam, scale, _grp), ks in self._groups().items():
            if fam == "flat":
                continue
            for k in ks:
                const += math.log(self.rows[k]["width"]) - ls + 0.5 * math.log(2.0 * math.pi)
                if fam == "halfnormal":
                    const -= math.log(2.0)
            if fam == "hierarchical_lognormal":
                const += math.log(self.rows[ks[0]]["hyper_width"]) - ls + 0.5 * math.log(2.0 * math.pi)
            if fam in ("lognormal", "hierarchical_lognormal"):
                jac.append(xp.sum(xp.log(th[np.asarray(ks)])))
        for j in jac:
            total = total + j
        return total + const

    def _pooled(self, theta_physical, hyper_physical):
        """c_k pooling fixed_tau, in penalty units (2 × −log density, constants dropped):
        Σ_k ((ln c_k − mu)/tau)² + ((mu − mu0)/s_mu)²,  mu = ln(hyper[0]), tau fixed (convex: no collapse)."""
        import jax.numpy as jnp

        ks = [k for k, r in enumerate(self.rows)
              if r.get("pooling") == "fixed_tau" and r["family"] == "lognormal" and not r["fixed"]]
        lc = jnp.log(jnp.asarray(theta_physical)[np.asarray(ks)])
        (hm,) = self.hyper_rows
        mu, tau = jnp.log(jnp.asarray(hyper_physical)[0]), float(hm["hyper_width"])
        return jnp.sum(((lc - mu) / tau) ** 2) + ((mu - hm["center"]) / hm["width"]) ** 2

    def term(self, theta_physical, hyper_physical=None):
        """The objective's prior term (JAX scalar), or None when mode is 'none' / every family is flat.
        ``hyper_physical``: the fitted hyperparameter exp(mu) when the prior has one (c_k pooling fixed_tau)."""
        if not self.active:
            return None
        if self.n_hyper and hyper_physical is None:
            raise ValueError("this prior has fitted hyperparameters (c_k pooling): pass hyper_physical")
        if self.mode == "penalty":
            r = self.residuals(theta_physical)
            import jax.numpy as jnp

            if not self.n_hyper:
                if self.aggregation == "mean":
                    if r.shape[0] == self.n:
                        return self.strength * jnp.mean(r * r)
                    return self.strength * (jnp.sum(r * r) / self.n)
                return self.strength * jnp.sum(r * r)
            total = jnp.sum(r * r) + self._pooled(theta_physical, hyper_physical)
            return self.strength * (total / self.n if self.aggregation == "mean" else total)
        return self.neg_log_density(theta_physical, strength=self.strength)

    # ---- provenance ----
    def to_csv(self, path) -> str:
        """Write priors_resolved.csv; return its sha256."""
        p = Path(path)
        with p.open("w", newline="", encoding="utf-8") as fh:
            cal = self.calibration or {}
            nv = cal.get("noise_var") or {}
            cal_cols = {"noise_var_rule": cal.get("noise_var_rule", ""),
                        **{f"noise_var_{m}": (repr(float(nv[m])) if m in nv else "") for m in MODALITIES},
                        "kappa_1": "" if cal.get("kappa_1") is None else repr(float(cal["kappa_1"]))}
            wr = csv.DictWriter(fh, fieldnames=list(RESOLVED_COLUMNS) + ["mode", "strength", "aggregation"]
                                + list(cal_cols))
            wr.writeheader()
            for r in list(self.rows) + list(self.hyper_rows):
                wr.writerow({**{k: _fmt(r[k]) for k in RESOLVED_COLUMNS}, "mode": self.mode,
                             "strength": repr(float(self.strength)), "aggregation": self.aggregation, **cal_cols})
        return hashlib.sha256(p.read_bytes()).hexdigest()

    @classmethod
    def from_csv(cls, path) -> "Prior":
        """Read a run's priors_resolved.csv (rebuilds and profiles use the run's priors, never the current files)."""
        with Path(path).open(encoding="utf-8") as fh:
            raw = list(csv.DictReader(fh))
        if not raw:
            raise PriorSpecError(f"{path} is empty")
        num = ("center", "width", "hyper_width", "mass_inside_bounds", "lower", "upper")
        rows = [{k: (float(v) if k in num else (v == "True") if k == "fixed" else v)
                 for k, v in r.items() if k in RESOLVED_COLUMNS} for r in raw]
        hyper = [r for r in rows if r["group"] == "c_k_hyper"]
        rows = [r for r in rows if r["group"] != "c_k_hyper"]
        return cls(rows=rows, mode=raw[0]["mode"], strength=float(raw[0]["strength"]),
                   aggregation=raw[0]["aggregation"], source="priors_resolved.csv", initialization={},
                   spec_path=str(path), hyper_rows=hyper)

    def metadata(self, csv_sha256=None) -> dict:
        spec_sha = None
        if self.spec_path and Path(self.spec_path).is_file():
            spec_sha = hashlib.sha256(Path(self.spec_path).read_bytes()).hexdigest()
        return {"spec_file": self.spec_path, "spec_sha256": spec_sha, "resolved_file": "priors_resolved.csv",
                "resolved_sha256": csv_sha256, "mode": self.mode, "strength": self.strength,
                "aggregation": self.aggregation, "source": self.source, "initialization": self.initialization,
                "n_parameters": self.n, "fallback_centres": self.fallback_entities(), "calibration": self.calibration,
                "hyperparameters": [{k: h[k] for k in ("parameter", "family", "center", "width", "lower", "upper",
                                                       "source")} for h in self.hyper_rows]}

    # ---- adapters (no new dependencies) ----
    def _sigma_eff(self, w):
        """sd of the normalized density whose −log equals this term (up to a constant) for one residual."""
        if self.mode == "penalty":
            kappa = self.strength / self.n if self.aggregation == "mean" else self.strength
            return w / math.sqrt(2.0 * kappa)
        return w / math.sqrt(self.strength)

    def to_petab(self):
        """PEtab v1 parameter-table rows (pandas DataFrame) with objective and initialization prior columns.
        parameterScale is 'log' (the multistart is log-uniform in the bounds: initializationPriorType
        parameterScaleUniform). Raises for families PEtab v1 cannot express (hierarchical_lognormal)."""
        import pandas as pd

        if self.n_hyper:
            raise ValueError("c_k pooling (fitted hyperparameter mu) has no PEtab v1 parameter-table form")
        out = []
        for r in self.rows:
            fam, lo, hi = r["family"], r["lower"], r["upper"]
            row = {"parameterId": _petab_id(r["parameter"]), "parameterName": r["parameter"], "parameterScale": "log",
                   "lowerBound": lo, "upperBound": hi, "estimate": 1,
                   "initializationPriorType": "parameterScaleUniform",
                   "initializationPriorParameters": f"{math.log(lo)!r};{math.log(hi)!r}"}
            if self.mode == "none" or fam == "flat":
                row.update(objectivePriorType="uniform", objectivePriorParameters=f"{lo!r};{hi!r}")
            elif fam == "hierarchical_lognormal":
                raise ValueError(f"{r['parameter']}: hierarchical_lognormal has no PEtab v1 parameter-table form")
            else:
                s = self._sigma_eff(r["width"])
                if fam == "halfnormal":
                    row.update(objectivePriorType="normal", objectivePriorParameters=f"0.0;{s!r}")
                elif fam == "normal" and r["scale"] == "linear":
                    row.update(objectivePriorType="normal", objectivePriorParameters=f"{r['center']!r};{s!r}")
                elif fam == "lognormal" and self.mode == "likelihood":
                    row.update(objectivePriorType="logNormal",
                               objectivePriorParameters=f"{math.log(r['center'])!r};{s!r}")
                else:  # log-scale normal, or a lognormal penalty (no 1/θ Jacobian)
                    row.update(objectivePriorType="parameterScaleNormal",
                               objectivePriorParameters=f"{math.log(r['center'])!r};{s!r}")
            out.append(row)
        return pd.DataFrame(out)

    def to_numpyro(self):
        """{parameter: (numpyro distribution, space)} with space 'linear' (density over θ) or 'log' (density over
        ln θ). −Σ log_prob equals the objective term up to a constant. Raises for hierarchical_lognormal."""
        import numpyro.distributions as dist

        if self.n_hyper:
            raise ValueError("c_k pooling (fitted hyperparameter mu) needs a hierarchical NumPyro model")
        out = {}
        for r in self.rows:
            fam, lo, hi = r["family"], r["lower"], r["upper"]
            if self.mode == "none" or fam == "flat":
                out[r["parameter"]] = (dist.Uniform(lo, hi), "linear")
                continue
            if fam == "hierarchical_lognormal":
                raise ValueError(f"{r['parameter']}: hierarchical_lognormal needs a group-level sample site; "
                                 "not translated")
            s = self._sigma_eff(r["width"])
            if fam == "halfnormal":
                out[r["parameter"]] = (dist.HalfNormal(s), "linear")
            elif fam == "normal" and r["scale"] == "linear":
                out[r["parameter"]] = (dist.Normal(r["center"], s), "linear")
            elif fam == "lognormal" and self.mode == "likelihood":
                out[r["parameter"]] = (dist.LogNormal(math.log(r["center"]), s), "linear")
            else:
                out[r["parameter"]] = (dist.Normal(math.log(r["center"]), s), "log")
        return out


def _fmt(v):
    if isinstance(v, bool):
        return str(v)
    return repr(float(v)) if isinstance(v, float) else v


def _petab_id(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def default_prior_file() -> Path:
    """priors_lognormal.toml (the shipped default since PRIOR-B) next to the repository's config.toml."""
    return Path(__file__).resolve().parents[1] / "priors_lognormal.toml"


def resolve_prior_path(value, config_path=None) -> Path:
    """[networkmodel] prior_file: absolute, or relative to the config file's folder; empty -> priors_lognormal.toml."""
    if not value:
        return default_prior_file()
    p = Path(value)
    if p.is_absolute():
        return p
    base = Path(config_path).resolve().parent if config_path else Path.cwd()
    cand = base / p
    return cand if cand.is_file() else default_prior_file().parent / p
