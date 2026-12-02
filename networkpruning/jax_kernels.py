"""JIT-compiled kernels of the network pruning: triplet scores, pruning flags, sparse tensor, identifiability.

Importing the module enables JAX 64-bit mode. ``FLAG_*`` are the bits of ``TripletTable.flags``
(``FLAG_OVER_BUDGET`` is defined but not set by these kernels).
"""
from __future__ import annotations
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

FLAG_LOW_SCORE = jnp.uint32(1 << 0)
FLAG_LOW_SUPPORT = jnp.uint32(1 << 1)
FLAG_SELF_LOOP = jnp.uint32(1 << 2)
FLAG_MISSING_SITE_OBS = jnp.uint32(1 << 3)
FLAG_MISSING_KINASE_OBS = jnp.uint32(1 << 4)
FLAG_OVER_BUDGET = jnp.uint32(1 << 5)


@jax.jit
def score_triplets(edge_weight, support_count, site_observed, kinase_observed, kinase_ids, substrate_ids):
    """Score of each triplet.

    ``log1p(edge_weight) + 0.5·log1p(support_count) + 0.25·site_observed + 0.25·kinase_observed
    − 0.5·(kinase_ids == substrate_ids)``.

    Args:
        edge_weight (jax.Array): Edge weights.
        support_count (jax.Array): Supporting row counts.
        site_observed (jax.Array): Boolean site-observed mask.
        kinase_observed (jax.Array): Boolean kinase-observed mask.
        kinase_ids (jax.Array): Kinase ids (compared with ``substrate_ids`` for self-loops).
        substrate_ids (jax.Array): Substrate ids.

    Returns:
        jax.Array: float64 scores.
    """
    score = jnp.log1p(edge_weight.astype(jnp.float64)) + 0.5 * jnp.log1p(support_count.astype(jnp.float64))
    score = score + 0.25 * site_observed.astype(jnp.float64) + 0.25 * kinase_observed.astype(jnp.float64)
    score = score - 0.5 * (kinase_ids == substrate_ids).astype(jnp.float64)
    return score.astype(jnp.float64)


@jax.jit
def pruning_flags(score, support_count, site_observed, kinase_observed, kinase_ids, substrate_ids,
                  min_score, min_support, prune_self_loops, prune_missing_observations):
    """Pruning flag bits of each triplet (0 means keep).

    Args:
        score (jax.Array): Triplet scores; below ``min_score`` sets ``FLAG_LOW_SCORE``.
        support_count (jax.Array): Below ``min_support`` sets ``FLAG_LOW_SUPPORT``.
        site_observed (jax.Array): If false and ``prune_missing_observations``, sets ``FLAG_MISSING_SITE_OBS``.
        kinase_observed (jax.Array): If false and ``prune_missing_observations``, sets ``FLAG_MISSING_KINASE_OBS``.
        kinase_ids (jax.Array): Kinase ids.
        substrate_ids (jax.Array): Equal to ``kinase_ids`` and ``prune_self_loops`` sets ``FLAG_SELF_LOOP``.
        min_score (float): Score threshold.
        min_support (int): Support threshold.
        prune_self_loops (bool): Flag self-loops.
        prune_missing_observations (bool): Flag unobserved sites and kinases.

    Returns:
        jax.Array: uint32 flag bits.
    """
    flags = jnp.zeros(score.shape, dtype=jnp.uint32)
    flags = jnp.where(score < min_score, flags | FLAG_LOW_SCORE, flags)
    flags = jnp.where(support_count < min_support, flags | FLAG_LOW_SUPPORT, flags)
    flags = jnp.where((kinase_ids == substrate_ids) & prune_self_loops, flags | FLAG_SELF_LOOP, flags)
    flags = jnp.where((~site_observed) & prune_missing_observations, flags | FLAG_MISSING_SITE_OBS, flags)
    flags = jnp.where((~kinase_observed) & prune_missing_observations, flags | FLAG_MISSING_KINASE_OBS, flags)
    return flags


@jax.jit
def sparse_indices_values(kinase_ids, site_ids, substrate_ids, score):
    """COO indices and values of the sparse tensor.

    Args:
        kinase_ids (jax.Array): Kinase ids.
        site_ids (jax.Array): Site ids.
        substrate_ids (jax.Array): Substrate ids.
        score (jax.Array): Values.

    Returns:
        tuple: int32 indices of shape (n, 3) and float64 values.
    """
    return jnp.stack([kinase_ids, site_ids, substrate_ids], axis=1).astype(jnp.int32), score.astype(jnp.float64)


@jax.jit
def identifiability_kernel(indices, values):
    """Retained mask, group ids of identical indices, absolute values and redundancy of sparse tensor entries.

    Args:
        indices (jax.Array): COO indices, shape (n, 3).
        values (jax.Array): Entry values.

    Returns:
        tuple: ``retained`` (|value| > float64 epsilon), ``group_id`` (0-based id per distinct index, in
        lexicographic order), ``norms`` (|value|) and ``redundancy`` (1 − retained).
    """
    norms = jnp.abs(values).astype(jnp.float64)
    retained = norms > jnp.finfo(jnp.float64).eps
    idx64 = indices.astype(jnp.int64)
    order = jnp.lexsort((idx64[:, 2], idx64[:, 1], idx64[:, 0]))
    sorted_idx = idx64[order]
    new_group = jnp.concatenate([
        jnp.array([True]),
        jnp.any(sorted_idx[1:] != sorted_idx[:-1], axis=1),
    ])
    gid_sorted = jnp.cumsum(new_group.astype(jnp.int32)) - 1
    gid = jnp.empty_like(gid_sorted).at[order].set(gid_sorted)
    redundancy = 1.0 - retained.astype(jnp.float64)
    return retained, gid, norms, redundancy
