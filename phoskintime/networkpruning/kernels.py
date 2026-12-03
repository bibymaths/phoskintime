"""Kernels of the network pruning in numpy: triplet scores, pruning flags, sparse tensor, identifiability, the top-k
cap and the feed-forward motif search (PHASE_FINAL_ADD7 item 1: numpy, no JAX, no numba).

Checked against the former JAX kernels (.final/reports/C_E_NUMPY_NUMBA.md): identical flags, retained sets, sparse
indices, identifiability output and motif rows and order on the synthetic network and on random networks of 6.6k and
220k rows; scores within one ulp (log1p). ``FLAG_*`` are the bits of ``TripletTable.flags`` (``FLAG_OVER_BUDGET`` is
defined but not set here).
"""
from __future__ import annotations

import numpy as np

FLAG_LOW_SCORE = np.uint32(1 << 0)
FLAG_LOW_SUPPORT = np.uint32(1 << 1)
FLAG_SELF_LOOP = np.uint32(1 << 2)
FLAG_MISSING_SITE_OBS = np.uint32(1 << 3)
FLAG_MISSING_KINASE_OBS = np.uint32(1 << 4)
FLAG_OVER_BUDGET = np.uint32(1 << 5)


def score_triplets(edge_weight, support_count, site_observed, kinase_observed, kinase_ids, substrate_ids):
    """Score of each triplet: ``log1p(edge_weight) + 0.5·log1p(support_count) + 0.25·site_observed +
    0.25·kinase_observed − 0.5·(kinase_ids == substrate_ids)`` (float64)."""
    score = np.log1p(np.asarray(edge_weight, np.float64)) + 0.5 * np.log1p(np.asarray(support_count, np.float64))
    score = score + 0.25 * np.asarray(site_observed, np.float64) + 0.25 * np.asarray(kinase_observed, np.float64)
    return score - 0.5 * (np.asarray(kinase_ids) == np.asarray(substrate_ids)).astype(np.float64)


def pruning_flags(score, support_count, site_observed, kinase_observed, kinase_ids, substrate_ids,
                  min_score, min_support, prune_self_loops, prune_missing_observations):
    """Pruning flag bits of each triplet (uint32; 0 means keep): score below ``min_score``, support below
    ``min_support``, self-loops (``prune_self_loops``), unobserved sites and kinases (``prune_missing_observations``)."""
    flags = np.zeros(np.shape(score), np.uint32)
    flags[np.asarray(score) < min_score] |= FLAG_LOW_SCORE
    flags[np.asarray(support_count) < min_support] |= FLAG_LOW_SUPPORT
    if prune_self_loops:
        flags[np.asarray(kinase_ids) == np.asarray(substrate_ids)] |= FLAG_SELF_LOOP
    if prune_missing_observations:
        flags[~np.asarray(site_observed, bool)] |= FLAG_MISSING_SITE_OBS
        flags[~np.asarray(kinase_observed, bool)] |= FLAG_MISSING_KINASE_OBS
    return flags


def sparse_indices_values(kinase_ids, site_ids, substrate_ids, score):
    """COO indices (int32, shape (n, 3)) and values (float64) of the sparse tensor."""
    return (np.stack([kinase_ids, site_ids, substrate_ids], axis=1).astype(np.int32),
            np.asarray(score, np.float64))


def identifiability_kernel(indices, values):
    """``retained`` (|value| > float64 epsilon), ``group_id`` (0-based id per distinct index, lexicographic order),
    ``norms`` (|value|) and ``redundancy`` (1 − retained) of sparse tensor entries."""
    norms = np.abs(np.asarray(values, np.float64))
    retained = norms > np.finfo(np.float64).eps
    idx = np.asarray(indices, np.int64).reshape(-1, 3)
    if idx.shape[0] == 0:
        return retained, np.zeros(0, np.int32), norms, 1.0 - retained.astype(np.float64)
    order = np.lexsort((idx[:, 2], idx[:, 1], idx[:, 0]))
    s = idx[order]
    new_group = np.concatenate([[True], np.any(s[1:] != s[:-1], axis=1)])
    gid = np.empty(len(order), np.int32)
    gid[order] = np.cumsum(new_group, dtype=np.int32) - 1
    return retained, gid, norms, 1.0 - retained.astype(np.float64)


def top_k_keep(keep, score, max_triplets):
    """``keep`` restricted to the ``max_triplets`` highest-scoring kept triplets (stable order on ties)."""
    keep = np.asarray(keep, bool)
    if max_triplets is None or int(keep.sum()) <= int(max_triplets):
        return keep
    order = np.argsort(np.where(keep, -np.asarray(score, float), np.inf), kind="stable")[: int(max_triplets)]
    mask = np.zeros_like(keep)
    mask[order] = True
    return keep & mask


def feed_forward_motifs(src, dst, score, max_motifs):
    """Feed-forward triangles a -> b -> c with a -> c: rows (a, b, c, geometric mean of the three edge scores).

    Edges are taken in first-occurrence order with the last score winning and self-edges dropped; for each edge (a, b)
    the out-edges (b, c) of b are visited in that order, and the search stops after ``max_motifs`` rows (the order of
    the former quadratic search, in O(E · out-degree)).
    """
    edge = {}
    for a, b, s in zip(src, dst, score):
        if a != b:
            edge[(int(a), int(b))] = float(s)
    out = {}
    for (a, b) in edge:
        out.setdefault(a, []).append(b)
    rows = []
    for (a, b), sab in edge.items():
        for c in out.get(b, ()):
            if c in (a, b):
                continue
            sac = edge.get((a, c))
            if sac is not None:
                rows.append((a, b, c, (sab * edge[(b, c)] * sac) ** (1 / 3)))
                if len(rows) >= max_motifs:
                    return rows
    return rows
