"""Data classes of the network pruning: configuration, encoded network, triplets, sparse tensor, motifs, diagnostics."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class NetworkPreprocessingConfig:
    """Settings of the network pruning.

    Attributes:
        min_triplet_score (float): Minimum triplet score (the larger of this and ``discovery_threshold`` is used).
        discovery_threshold (float): Minimum triplet score.
        min_support_count (int): Minimum number of input rows supporting a triplet.
        max_triplets (int | None): Keep at most this many triplets (highest scores); None for no limit.
        batch_size (int): Stored; not read by the pruning functions.
        dtype (str): Stored; not read by the pruning functions.
        enable_motifs (bool): Detect feed-forward motifs.
        enable_identifiability (bool): Compute the identifiability diagnostics.
        prune_self_loops (bool): Remove triplets whose kinase and substrate are the same protein.
        prune_missing_observations (bool): Remove triplets whose site or kinase is not observed.
        output_subdir (str): Subfolder for exports and plots.
        export_sparse_tensor (bool): Write the sparse tensor (CSV and ``.npz``).
        generate_plots (bool): Write the summary plots.
        export_csv (bool): Write the CSV tables and the summary JSON.
        dense_motif_node_limit (int): Stored; not read by the pruning functions.
        max_motifs (int): Maximum number of motifs.
        score_weights (Mapping[str, float]): Stored; not read by the pruning functions.
    """
    min_triplet_score: float = 0.0
    discovery_threshold: float = 0.0
    min_support_count: int = 1
    max_triplets: int | None = None
    batch_size: int = 65536
    dtype: str = "float64"
    enable_motifs: bool = True
    enable_identifiability: bool = True
    prune_self_loops: bool = True
    prune_missing_observations: bool = False
    output_subdir: str = "networkpruning"
    export_sparse_tensor: bool = True
    generate_plots: bool = True
    export_csv: bool = True
    dense_motif_node_limit: int = 256
    max_motifs: int = 10000
    score_weights: Mapping[str, float] = field(default_factory=dict)

    @staticmethod
    def from_args(args: Any) -> "NetworkPreprocessingConfig":
        """Build the configuration from ``network_preprocessing_*`` attributes of an argument namespace.

        Missing attributes take the defaults; ``network_preprocessing_max_triplets == 0`` means no limit.
        ``dtype``, ``dense_motif_node_limit``, ``max_motifs`` and ``score_weights`` keep their defaults.

        Args:
            args (Any): Object with ``network_preprocessing_*`` attributes (e.g. ``argparse.Namespace``).

        Returns:
            NetworkPreprocessingConfig: The configuration.
        """
        return NetworkPreprocessingConfig(
            min_triplet_score=float(getattr(args, "network_preprocessing_min_score", 0.0)),
            discovery_threshold=float(getattr(args, "network_preprocessing_discovery_threshold", 0.0)),
            min_support_count=int(getattr(args, "network_preprocessing_min_support", 1)),
            max_triplets=(None if getattr(args, "network_preprocessing_max_triplets", None) == 0 else getattr(args,
                                                                                                              "network_preprocessing_max_triplets",
                                                                                                              None)),
            batch_size=int(getattr(args, "network_preprocessing_batch_size", 65536)),
            enable_motifs=bool(getattr(args, "network_preprocessing_enable_motifs", True)),
            enable_identifiability=bool(getattr(args, "network_preprocessing_enable_identifiability", True)),
            prune_self_loops=bool(getattr(args, "network_preprocessing_prune_self_loops", True)),
            prune_missing_observations=bool(getattr(args, "network_preprocessing_prune_missing_observations", False)),
            output_subdir=str(getattr(args, "network_preprocessing_output_subdir", "networkpruning")),
            export_sparse_tensor=bool(getattr(args, "network_preprocessing_export_sparse_tensor", True)),
            generate_plots=bool(getattr(args, "network_preprocessing_generate_plots", True)),
            export_csv=bool(getattr(args, "network_preprocessing_export_csv", True)),
        )


@dataclass(frozen=True)
class EncodedNetwork:
    """Kinase network as integer-coded triplets, one entry per distinct (kinase, protein, site).

    Attributes:
        kinase_ids (jax.Array): Kinase index into ``kinase_labels``.
        substrate_ids (jax.Array): Substrate index into ``substrate_labels``.
        kinase_node_ids (jax.Array): Kinase index in the joint kinase/substrate node namespace.
        substrate_node_ids (jax.Array): Substrate index in the joint node namespace.
        site_ids (jax.Array): Site index into ``site_labels``.
        edge_weight (jax.Array): Maximum ``alpha`` of the triplet's input rows (1.0 without an ``alpha`` column).
        support_count (jax.Array): Number of input rows of the triplet.
        site_observed (jax.Array): Whether the site is in the phosphosite observations.
        kinase_observed (jax.Array): Whether the kinase is in the protein observations.
        kinase_labels (tuple[str, ...]): Sorted, upper-cased kinase names.
        substrate_labels (tuple[str, ...]): Sorted, upper-cased substrate names.
        site_labels (tuple[str, ...]): Sorted ``PROTEIN:psite`` labels.
    """
    kinase_ids: jax.Array
    substrate_ids: jax.Array
    kinase_node_ids: jax.Array
    substrate_node_ids: jax.Array
    site_ids: jax.Array
    edge_weight: jax.Array
    support_count: jax.Array
    site_observed: jax.Array
    kinase_observed: jax.Array
    kinase_labels: tuple[str, ...]
    substrate_labels: tuple[str, ...]
    site_labels: tuple[str, ...]


@dataclass(frozen=True)
class TripletTable:
    """Scored kinase -> (substrate, site) triplets.

    Attributes:
        kinase_ids (jax.Array): Kinase indices.
        site_ids (jax.Array): Site indices.
        substrate_ids (jax.Array): Substrate indices.
        score (jax.Array): Triplet scores.
        support_count (jax.Array): Supporting input rows.
        flags (jax.Array): Pruning flag bits (``jax_kernels.FLAG_*``); zero for retained triplets.
    """
    kinase_ids: jax.Array;
    site_ids: jax.Array;
    substrate_ids: jax.Array
    score: jax.Array;
    support_count: jax.Array;
    flags: jax.Array


@dataclass(frozen=True)
class SparseThetaTensor:
    """Sparse (kinase, site, substrate) tensor in coordinate form.

    Attributes:
        indices (jax.Array): Integer indices, shape (nnz, 3).
        values (jax.Array): Values (triplet scores), shape (nnz,).
        shape (tuple[int, int, int]): Numbers of kinases, sites and substrates.
    """
    indices: jax.Array;
    values: jax.Array;
    shape: tuple[int, int, int]


@dataclass(frozen=True)
class MotifTable:
    """Detected network motifs (feed-forward triangles a -> b -> c with a -> c).

    Attributes:
        motif_type (jax.Array): Motif type code (1 for the feed-forward triangle).
        node_a (jax.Array): First node.
        node_b (jax.Array): Middle node.
        node_c (jax.Array): Last node.
        edge_mask (jax.Array): Bit mask of the present edges (``0b111``).
        score (jax.Array): Geometric mean of the three edge scores.
        node_labels (tuple[str, ...]): Labels of the node ids (empty if the ids are not in one namespace).
    """
    motif_type: jax.Array;
    node_a: jax.Array;
    node_b: jax.Array;
    node_c: jax.Array
    edge_mask: jax.Array;
    score: jax.Array
    node_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentifiabilityDiagnostics:
    """Diagnostics of the sparse tensor entries (see ``networkpruning.api.preprocess_identifiability``).

    Attributes:
        retained_param_mask (jax.Array): Entries with absolute value above machine epsilon.
        group_id (jax.Array): Group of identical (kinase, site, substrate) indices.
        local_rank_estimate (int): Number of groups.
        redundancy_score (jax.Array): 1 − retained (per entry).
        design_column_norm (jax.Array): Absolute value of each entry.
    """
    retained_param_mask: jax.Array;
    group_id: jax.Array;
    local_rank_estimate: int
    redundancy_score: jax.Array;
    design_column_norm: jax.Array


@dataclass(frozen=True)
class NetworkPreprocessingResult:
    """Everything the pruning pipeline produced.

    Attributes:
        encoded (EncodedNetwork): Encoded input network.
        discovered (TripletTable): All scored triplets.
        pruned (TripletTable): Retained triplets.
        theta (SparseThetaTensor): Sparse tensor of the retained triplets.
        motifs (MotifTable | None): Motifs, if enabled.
        identifiability (IdentifiabilityDiagnostics | None): Diagnostics, if enabled.
        summary (Mapping[str, Any]): Counts ``n_discovered``, ``n_retained``, ``n_pruned``, ``n_motifs``,
            ``tensor_nnz``.
    """
    encoded: EncodedNetwork;
    discovered: TripletTable;
    pruned: TripletTable
    theta: SparseThetaTensor;
    motifs: MotifTable | None
    identifiability: IdentifiabilityDiagnostics | None;
    summary: Mapping[str, Any]
