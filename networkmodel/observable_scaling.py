"""Analytic observable scaling (T1.3; Loos, Krause, Hasenauer 2018), option ``[networkmodel] observable_scaling``.

Observable series j (a protein's total protein, a gene's mRNA, a phosphosite's occupancy), rows t with weights w, data y
and the UNNORMALISED model observable h(theta):

- "fold_change" (default, unchanged): prediction h(t) / h(base);
- "analytic_scale":        prediction s_j h with s_j = Σ w y h / Σ w h²;
- "analytic_scale_offset": prediction s_j h + b_j with s_j = cov_w(h, y) / var_w(h), b_j = ȳ_w − s_j h̄_w.

s and b are the exact inner minimisers of the weighted squared residual of their series under s >= S_MIN > 0
(DECISIONS_S6 3a: scales are positive, offsets signed), evaluated at every theta inside the objective (they are not
fitted parameters and have no prior). The residual is convex in s once b is profiled out, so the bounded minimiser is
s = max(s_free, S_MIN) and b = ȳ − s h̄ (exact at that s). A degenerate series (h ≡ 0, or constant h with an offset)
gets s = S_MIN; its prediction is then 0 (h ≡ 0) or ȳ (offset), as before. Entry points: `series_ids`,
`series_scales` and `scales_from_trajectory`.
"""

from __future__ import annotations

import numpy as np

MODES = ("fold_change", "analytic_scale", "analytic_scale_offset")
TINY = 1e-30
S_MIN = 1e-6  # smallest scale factor (DECISIONS_S6 3a); a series at S_MIN is predicted by its offset alone
MODALITIES = {"protein": ("prot", ("p_prot",)), "rna": ("rna", ("p_rna",)), "phospho": ("pho", ("p_pho", "s_pho"))}


def series_ids(loss_data, modality):
    """Return the series index of every observation row and the list of series keys.

    Args:
        loss_data (dict): The loss data; the index columns of ``modality`` are read (``p_prot``, ``p_rna``, or
            ``p_pho`` and ``s_pho``).
        modality (str): "protein", "rna" or "phospho".

    Returns:
        tuple: (ids, keys): ``ids`` (integer array) is the series index of every row; ``keys`` (list of tuples) are
            the unique series keys, ``(protein,)`` or ``(protein, site)`` indices, sorted.
    """
    suffix, columns = MODALITIES[modality]
    rows = np.stack([np.asarray(loss_data[c], dtype=np.int64) for c in columns], axis=1)
    keys, ids = np.unique(rows, axis=0, return_inverse=True)
    return np.asarray(ids).reshape(-1), [tuple(int(v) for v in k) for k in keys]


def series_scales(h, y, w, ids, n_series, mode, xp=np):
    """Return the closed-form (s, b) per series; b = 0 for "analytic_scale".

    Sums per series are taken with a one-hot matrix built from ``ids``. Ratios with a denominator <= ``TINY`` are 0,
    and series whose centred h has (numerically) zero weighted variance get s = 0 before the bound; s is then raised to
    at least ``S_MIN``.

    Args:
        h (array): Unnormalised model observable per row.
        y (array): Data per row.
        w (array): Weight per row.
        ids (array-like): Series index of every row (static, NumPy).
        n_series (int): Number of series.
        mode (str): "analytic_scale" or "analytic_scale_offset".
        xp (module): Array namespace, ``numpy`` or ``jax.numpy``.

    Returns:
        tuple: (s, b), arrays of length ``n_series``.

    Raises:
        ValueError: ``mode`` is not an analytic mode.
    """
    if mode not in MODES[1:]:
        raise ValueError(f"observable_scaling must be one of {MODES[1:]} here, got {mode!r}")
    ids = np.asarray(ids)
    onehot = xp.asarray((ids[:, None] == np.arange(int(n_series))[None, :]).astype(np.float64))

    def total(v):
        return onehot.T @ v

    def safe(num, den):
        ok = den > TINY
        return xp.where(ok, num / xp.where(ok, den, 1.0), 0.0)

    if mode == "analytic_scale":
        s = xp.maximum(safe(total(w * y * h), total(w * h * h)), S_MIN)
        return s, s * 0.0
    sw = total(w)
    h_mean, y_mean = safe(total(w * h), sw), safe(total(w * y), sw)
    dh = h - onehot @ h_mean
    var = total(w * dh * dh)
    flat = var <= 1e-24 * total(w * h * h) + TINY  # constant h within rounding: no scale is identified
    s = xp.where(flat, 0.0, safe(total(w * dh * (y - onehot @ y_mean)), xp.where(flat, 1.0, var)))
    s = xp.maximum(s, S_MIN)
    return s, y_mean - s * h_mean


def scales_from_trajectory(Y, loss_data, idx) -> dict:
    """Return the run's optimal (s, b) for the trajectory ``Y`` on the loss time grid, keyed like the exports.

    Keys are ("protein", gene), ("rna", gene) and ("phospho", gene, psite). Only series with observations are included.

    Args:
        Y (array): State trajectory on the loss time grid.
        loss_data (dict): The run's loss data (observations, weights, index columns, ``observable_scaling``,
            ``prot_map``, ``state_layout``).
        idx (Index): Index object with ``proteins`` and ``sites`` (gene and site names).

    Returns:
        dict: key -> ``(s, b)`` as floats.
    """
    import jax
    import jax.numpy as jnp

    from networkmodel.backend import _extract_offsets, _global_networkmodel_observable

    mode = str(loss_data.get("observable_scaling", "fold_change"))
    Y = jnp.asarray(Y, dtype=jnp.float64)
    offsets, counts = _extract_offsets(jnp.asarray(loss_data["prot_map"], dtype=jnp.int32))
    n_sites = jnp.asarray(loss_data.get("n_sites", counts), dtype=jnp.int32)
    max_count = int(np.max(np.asarray(loss_data["prot_map"], dtype=np.int32)[:, 1]))
    layout = str(loss_data.get("state_layout", "standard"))
    out = {}
    for modality, layer in (("protein", "protein"), ("rna", "mrna"), ("phospho", "phospho")):
        suffix = MODALITIES[modality][0]
        if not len(loss_data.get(f"obs_{suffix}", [])):
            continue
        p = jnp.asarray(loss_data[f"p_{suffix}"], dtype=jnp.int32)
        t = jnp.asarray(loss_data[f"t_{suffix}"], dtype=jnp.int32)
        sites = jnp.asarray(loss_data["s_pho"], dtype=jnp.int32) if layer == "phospho" else jnp.zeros_like(p)
        h = jax.vmap(lambda pi, si, ti: _global_networkmodel_observable(
            Y, offsets, counts, n_sites, pi, ti, layer=layer, site_idx=si, layout=layout, max_count=max_count,
            normalise=False))(p, sites, t)
        ids, keys = series_ids(loss_data, modality)
        s, b = series_scales(np.asarray(h), np.asarray(loss_data[f"obs_{suffix}"], float),
                             np.asarray(loss_data[f"w_{suffix}"], float), ids, len(keys), mode, xp=np)
        for j, key in enumerate(keys):
            gene = idx.proteins[key[0]]
            name = (modality, gene) if modality != "phospho" else (modality, gene, idx.sites[key[0]][key[1]])
            out[name] = (float(s[j]), float(b[j]))
    return out
