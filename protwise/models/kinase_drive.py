"""Optional time-varying kinase drive for the protwise models (KNOWN_ISSUES P10).

Config: ``[ode] kinase_drive = "constant"`` (default, legacy) | ``"kinopt"``.

- ``"constant"``: the legacy models. Every phosphorylation rate S_j is a constant. No drive object is built and the
  right-hand side is the cached legacy function (``make_local_model_rhs(model, n)``), so results are bit-identical
  to the code before this option existed.
- ``"kinopt"``: the phosphorylation rate of site j becomes S_j · u_j(t) with

      u_j(t) = Σ_k α_jk K_k(t) / Σ_k α_jk = 1 + Σ_k w_jk (K_k(t) − 1),   w_jk = α_jk / Σ_k' α_jk'

  α_jk = KinOpt "Alpha Values" (Gene, Psite, Kinase, Alpha) of the KinOpt workbook (``[ode.inputs] psite_excel``);
  K_k(t) = protein fold change of kinase k from the MS table (``[ode.inputs] protein_excel``, rows with an empty
  Psite, columns x1..xn on the protein time grid), divided by its value at the first time, so K_k(t0) = 1 exactly;
  interpolated with networkmodel.kinase_drive.KinaseDrive (monotone cubic Hermite, Fritsch–Carlson; the end values
  are held outside the knots, extrapolation "hold"). The second form of u_j is used in the code: it is algebraically
  the same and gives u_j(t0) = 1 exactly (K_k(t0) − 1 = 0), so S_j keeps its meaning as the rate at t0.

  Fallbacks (each counted, logged as a WARNING and recorded in metadata.json ``kinase_drive``):
    * a site with no kinase edge                → u_j ≡ 1;
    * a site whose edges have Σα = 0            → u_j ≡ 1;
    * an edge whose kinase has no usable protein series (absent, first value not finite or ≤ 0, fewer than two
      finite values) → K_k ≡ 1 for that edge, i.e. its term α_jk·1 stays in the weighted mean (its (K − 1) term
      is 0); a site all of whose kinases lack a series has u_j ≡ 1;
    * a non-finite α is counted and treated as 0; a negative α is an error (u_j would not be a weighted mean).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

KINASE_DRIVE_OPTIONS = ("constant", "kinopt")
DEFAULT_KINASE_DRIVE = "constant"
# Extrapolation of K_k(t) outside the measured knots: the end values are held (KinaseDrive "hold"). Fixed here
# (not read from [networkmodel] drive_extrapolation) so that protwise does not depend on the networkmodel config.
DRIVE_EXTRAPOLATION = "hold"


def parse_kinase_drive(cfg: Mapping[str, Any] | None) -> str:
    """Validated ``[ode] kinase_drive`` value from the [ode] config mapping (default ``"constant"``)."""
    value = (cfg or {}).get("kinase_drive", DEFAULT_KINASE_DRIVE)
    if not isinstance(value, str) or value.strip().lower() not in KINASE_DRIVE_OPTIONS:
        raise ValueError(f"[ode] kinase_drive must be one of {list(KINASE_DRIVE_OPTIONS)}, got {value!r} "
                         "(see the protwise Models documentation page, 'Time-varying kinase drive').")
    return value.strip().lower()


def configured_kinase_drive() -> str:
    """``[ode] kinase_drive`` of the active protwise config (config.toml or the runner's --conf file)."""
    from config.constants import _CFG  # the same [ode] mapping every other protwise setting is read from

    return parse_kinase_drive(_CFG)


def _norm_name(values) -> pd.Series:
    return pd.Series(values).astype(str).str.strip().str.upper()


def _norm_site(values) -> pd.Series:
    return pd.Series(values).astype(str).str.strip()


def _time_columns(df: pd.DataFrame) -> list[str]:
    return sorted([c for c in df.columns if re.fullmatch(r"x\d+", str(c))], key=lambda c: int(str(c)[1:]))


class SiteDrive:
    """u(t) for the sites of one gene: u = 1 + W (K(t) − 1).

    Args:
        W: (n_sites, n_kinases) normalized weights w_jk (rows of driven sites sum to the share of α carried by kinases
           with a series; rows of undriven sites are 0).
        drives: list of (KinaseDrive, number of kinases) groups; their evaluated rows, concatenated in order, are the
           kinase columns of W.
        site_names, kinase_names: labels (reporting only).
    """

    def __init__(self, W, drives, site_names=(), kinase_names=()):
        self.W = np.atleast_2d(np.asarray(W, dtype=np.float64))
        self.drives = list(drives)
        self.n_sites = int(self.W.shape[0])
        self.site_names = list(site_names)
        self.kinase_names = list(kinase_names)
        if sum(int(n) for _, n in self.drives) != self.W.shape[1]:
            raise ValueError("SiteDrive: the kinase groups do not match the columns of W.")
        self._jax_cache = None

    def _jax_arrays(self):
        if self._jax_cache is None:
            import jax.numpy as jnp

            self._jax_cache = (jnp.asarray(self.W),
                               [(jnp.asarray(d.grid), jnp.asarray(d.Kmat), jnp.asarray(d.slopes)) for d, _ in
                                self.drives])
        return self._jax_cache

    def kinases(self, t, xp=np):
        """K(t) for the kinase columns of W (vector)."""
        if xp is np:
            parts = [np.asarray(d.evaluate(float(t)), dtype=np.float64) for d, _ in self.drives]
            return np.concatenate(parts) if parts else np.zeros(0)
        _, arrays = self._jax_arrays()
        parts = [d.evaluate(t, xp=xp, grid=g, Kmat=K, slopes=s) for (d, _), (g, K, s) in zip(self.drives, arrays)]
        return xp.concatenate(parts) if parts else xp.zeros(0)

    def u(self, t, xp=np):
        """u_j(t) for every site of the gene (vector of length n_sites). xp = numpy (default) or jax.numpy."""
        if self.W.shape[1] == 0:
            return xp.ones(self.n_sites)
        W = self.W if xp is np else self._jax_arrays()[0]
        return 1.0 + W @ (self.kinases(t, xp=xp) - 1.0)

    def u_many(self, times):
        """u at many times, shape (n_sites, n_times) (numpy)."""
        return np.stack([self.u(float(t)) for t in np.asarray(times, dtype=np.float64)], axis=1)


@dataclass
class ProtwiseDriveInputs:
    """α table and kinase protein series for the ``"kinopt"`` drive, built once per run (``from_tables``)."""

    alpha: pd.DataFrame  # columns gene, psite, kinase, alpha (normalized names; duplicates removed)
    series: dict  # kinase -> (knot times, K values normalized to K(t0) = 1)
    time_points: np.ndarray
    report: dict = field(default_factory=dict)

    @classmethod
    def from_tables(cls, alpha_df: pd.DataFrame, protein_df: pd.DataFrame, time_points) -> "ProtwiseDriveInputs":
        """``alpha_df``: KinOpt "Alpha Values" (Gene, Psite, Kinase, Alpha). ``protein_df``: the MS table (GeneID,
        Psite, x1..xn; rows with an empty Psite are protein rows). ``time_points``: protein time grid for x1..xn."""
        t = np.asarray(time_points, dtype=np.float64).reshape(-1)
        report: dict = {}

        missing = [c for c in ("Gene", "Psite", "Kinase", "Alpha") if c not in alpha_df.columns]
        if missing:
            raise ValueError(f"kinase_drive = 'kinopt': KinOpt 'Alpha Values' lacks column(s) {missing}.")
        a = pd.DataFrame({"gene": _norm_name(alpha_df["Gene"].values), "psite": _norm_site(alpha_df["Psite"].values),
                          "kinase": _norm_name(alpha_df["Kinase"].values),
                          "alpha": pd.to_numeric(pd.Series(alpha_df["Alpha"].values), errors="coerce")})
        nonfinite = ~np.isfinite(a["alpha"].to_numpy(dtype=np.float64))
        report["alpha_rows"] = int(len(a))
        report["alpha_nonfinite_rows_set_to_zero"] = int(nonfinite.sum())
        if nonfinite.any():
            logger.warning("[kinase drive] %d KinOpt alpha value(s) not finite; treated as 0.", int(nonfinite.sum()))
            a.loc[nonfinite, "alpha"] = 0.0
        negative = a["alpha"] < 0
        if negative.any():
            rows = a.loc[negative].head(10).to_dict("records")
            raise ValueError(f"kinase_drive = 'kinopt': {int(negative.sum())} negative KinOpt alpha value(s), e.g. "
                             f"{rows}; u_j(t) is a weighted mean and needs alpha >= 0.")
        dup = a.duplicated(subset=["gene", "psite", "kinase"], keep="first")
        report["alpha_duplicate_rows_dropped"] = int(dup.sum())
        if dup.any():
            logger.warning("[kinase drive] %d duplicate (Gene, Psite, Kinase) alpha row(s); the first is used.",
                           int(dup.sum()))
            a = a.loc[~dup]

        gcol = "GeneID" if "GeneID" in protein_df.columns else ("Gene" if "Gene" in protein_df.columns else None)
        if gcol is None or "Psite" not in protein_df.columns:
            raise ValueError(f"kinase_drive = 'kinopt': the MS table needs GeneID and Psite columns; found "
                             f"{list(protein_df.columns)}.")
        xcols = _time_columns(protein_df)
        if len(xcols) != t.size:
            raise ValueError(f"kinase_drive = 'kinopt': the MS table has {len(xcols)} time columns (x1..x{len(xcols)}) "
                             f"but the protein time grid has {t.size} points.")
        psite = protein_df["Psite"]
        prot = protein_df.loc[psite.isna() | psite.astype(str).str.strip().isin(["", "nan", "NaN"])]
        names = _norm_name(prot[gcol].values)
        values = prot[xcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        series, unusable, duplicates = {}, [], []
        for name, row in zip(names, values):
            if name in series or name in unusable:
                duplicates.append(name)
                continue
            v0 = row[0]
            finite = np.isfinite(row)
            if not (np.isfinite(v0) and v0 > 0) or finite.sum() < 2:
                unusable.append(name)
                continue
            series[name] = (t[finite], row[finite] / v0)
        report.update({"protein_series": len(series), "protein_series_unusable": sorted(set(unusable)),
                       "protein_series_duplicate_rows_ignored": sorted(set(duplicates)),
                       "protein_series_with_gaps": sorted(k for k, (g, _) in series.items() if g.size < t.size),
                       "extrapolation": DRIVE_EXTRAPOLATION})
        if unusable:
            logger.warning("[kinase drive] %d protein series unusable (first value not finite or <= 0, or fewer than "
                           "two finite values); those kinases use K = 1: %s", len(set(unusable)),
                           sorted(set(unusable))[:20])
        if duplicates:
            logger.warning("[kinase drive] %d protein(s) with more than one protein row in the MS table; the first row "
                           "is used: %s", len(set(duplicates)), sorted(set(duplicates))[:20])
        return cls(alpha=a.reset_index(drop=True), series=series, time_points=t, report=report)

    def for_gene(self, gene, psites):
        """(SiteDrive or None, report) for one gene with sites ``psites`` in the model's site order.

        None means no site of the gene is driven (every u_j ≡ 1); the caller then uses the legacy constant RHS."""
        from networkmodel.kinase_drive import KinaseDrive

        g = str(gene).strip().upper()
        sites = [str(s).strip() for s in list(psites)]
        sub = self.alpha.loc[self.alpha["gene"] == g]
        rep = {"sites": len(sites), "sites_driven": [], "sites_no_edge": [], "sites_zero_alpha": [],
               "sites_no_kinase_series": [], "edges": 0, "edges_kinase_without_series": 0,
               "kinases_without_series": []}
        kinase_cols: list[str] = []
        rows: list[dict] = []
        no_series = set()
        for s in sites:
            edges = sub.loc[sub["psite"] == s]
            rep["edges"] += int(len(edges))
            weights: dict = {}
            if edges.empty:
                rep["sites_no_edge"].append(s)
            else:
                total = float(edges["alpha"].sum())
                if not total > 0.0:
                    rep["sites_zero_alpha"].append(s)
                else:
                    for k, al in zip(edges["kinase"], edges["alpha"]):
                        if k not in self.series:
                            rep["edges_kinase_without_series"] += 1
                            no_series.add(k)
                            continue  # K_k ≡ 1: its (K_k − 1) term is 0, its α stays in the denominator
                        if al > 0.0:
                            weights[k] = float(al) / total
                    if weights:
                        rep["sites_driven"].append(s)
                    else:
                        rep["sites_no_kinase_series"].append(s)
            rows.append(weights)
            for k in weights:
                if k not in kinase_cols:
                    kinase_cols.append(k)
        rep["kinases_without_series"] = sorted(no_series)
        rep["counts"] = {"sites": len(sites), "sites_driven": len(rep["sites_driven"]),
                         "sites_no_edge": len(rep["sites_no_edge"]), "sites_zero_alpha": len(rep["sites_zero_alpha"]),
                         "sites_no_kinase_series": len(rep["sites_no_kinase_series"]), "edges": rep["edges"],
                         "edges_kinase_without_series": rep["edges_kinase_without_series"],
                         "kinases_without_series": len(no_series)}
        for key, label in (("sites_no_edge", "no kinase edge"), ("sites_zero_alpha", "sum of alpha = 0"),
                           ("sites_no_kinase_series", "no kinase with a protein series")):
            if rep[key]:
                logger.warning("[%s] kinase drive: %d site(s) with %s use u = 1 (constant): %s", gene, len(rep[key]),
                               label, rep[key])
        if no_series:
            logger.warning("[%s] kinase drive: %d edge(s) to %d kinase(s) without a protein series use K = 1: %s",
                           gene, rep["edges_kinase_without_series"], len(no_series), sorted(no_series)[:20])
        if not kinase_cols:
            return None, rep

        # Group kinases that share a knot grid (all-finite series share the protein grid) into one KinaseDrive.
        groups: dict = {}
        for k in kinase_cols:
            knots, _ = self.series[k]
            groups.setdefault(tuple(knots.tolist()), []).append(k)
        ordered, drives = [], []
        for knots, members in groups.items():
            Kmat = np.vstack([self.series[k][1] for k in members])
            drives.append((KinaseDrive(np.asarray(knots), Kmat, extrapolation=DRIVE_EXTRAPOLATION, tau=1.0),
                           len(members)))
            ordered.extend(members)
        W = np.zeros((len(sites), len(ordered)), dtype=np.float64)
        col = {k: i for i, k in enumerate(ordered)}
        for j, weights in enumerate(rows):
            for k, w in weights.items():
                W[j, col[k]] = w
        rep["kinases"] = ordered
        return SiteDrive(W, drives, site_names=sites, kinase_names=ordered), rep


def summarize_reports(per_gene: Mapping[str, dict | None]) -> dict:
    """Totals of the per-gene fallback counts (for metadata.json)."""
    totals: dict = {}
    for rep in per_gene.values():
        for k, v in ((rep or {}).get("counts") or {}).items():
            totals[k] = totals.get(k, 0) + int(v)
    totals["genes_without_driven_site"] = sum(1 for r in per_gene.values() if r and not r.get("sites_driven"))
    return totals
