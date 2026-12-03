"""Data classes of the network pruning: configuration, encoded network, triplets, sparse tensor, motifs, diagnostics."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping
import numpy as np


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
        kinase_ids (np.ndarray): Kinase index into ``kinase_labels``.
        substrate_ids (np.ndarray): Substrate index into ``substrate_labels``.
        kinase_node_ids (np.ndarray): Kinase index in the joint kinase/substrate node namespace.
        substrate_node_ids (np.ndarray): Substrate index in the joint node namespace.
        site_ids (np.ndarray): Site index into ``site_labels``.
        edge_weight (np.ndarray): Maximum ``alpha`` of the triplet's input rows (1.0 without an ``alpha`` column).
        support_count (np.ndarray): Number of input rows of the triplet.
        site_observed (np.ndarray): Whether the site is in the phosphosite observations.
        kinase_observed (np.ndarray): Whether the kinase is in the protein observations.
        kinase_labels (tuple[str, ...]): Sorted, upper-cased kinase names.
        substrate_labels (tuple[str, ...]): Sorted, upper-cased substrate names.
        site_labels (tuple[str, ...]): Sorted ``PROTEIN:psite`` labels.
    """
    kinase_ids: np.ndarray
    substrate_ids: np.ndarray
    kinase_node_ids: np.ndarray
    substrate_node_ids: np.ndarray
    site_ids: np.ndarray
    edge_weight: np.ndarray
    support_count: np.ndarray
    site_observed: np.ndarray
    kinase_observed: np.ndarray
    kinase_labels: tuple[str, ...]
    substrate_labels: tuple[str, ...]
    site_labels: tuple[str, ...]


@dataclass(frozen=True)
class TripletTable:
    """Scored kinase -> (substrate, site) triplets.

    Attributes:
        kinase_ids (np.ndarray): Kinase indices.
        site_ids (np.ndarray): Site indices.
        substrate_ids (np.ndarray): Substrate indices.
        score (np.ndarray): Triplet scores.
        support_count (np.ndarray): Supporting input rows.
        flags (np.ndarray): Pruning flag bits (``kernels.FLAG_*``); zero for retained triplets.
    """
    kinase_ids: np.ndarray;
    site_ids: np.ndarray;
    substrate_ids: np.ndarray
    score: np.ndarray;
    support_count: np.ndarray;
    flags: np.ndarray


@dataclass(frozen=True)
class SparseThetaTensor:
    """Sparse (kinase, site, substrate) tensor in coordinate form.

    Attributes:
        indices (np.ndarray): Integer indices, shape (nnz, 3).
        values (np.ndarray): Values (triplet scores), shape (nnz,).
        shape (tuple[int, int, int]): Numbers of kinases, sites and substrates.
    """
    indices: np.ndarray;
    values: np.ndarray;
    shape: tuple[int, int, int]


@dataclass(frozen=True)
class MotifTable:
    """Detected network motifs (feed-forward triangles a -> b -> c with a -> c).

    Attributes:
        motif_type (np.ndarray): Motif type code (1 for the feed-forward triangle).
        node_a (np.ndarray): First node.
        node_b (np.ndarray): Middle node.
        node_c (np.ndarray): Last node.
        edge_mask (np.ndarray): Bit mask of the present edges (``0b111``).
        score (np.ndarray): Geometric mean of the three edge scores.
        node_labels (tuple[str, ...]): Labels of the node ids (empty if the ids are not in one namespace).
    """
    motif_type: np.ndarray;
    node_a: np.ndarray;
    node_b: np.ndarray;
    node_c: np.ndarray
    edge_mask: np.ndarray;
    score: np.ndarray
    node_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentifiabilityDiagnostics:
    """Diagnostics of the sparse tensor entries (see ``phoskintime.networkpruning.api.preprocess_identifiability``).

    Attributes:
        retained_param_mask (np.ndarray): Entries with absolute value above machine epsilon.
        group_id (np.ndarray): Group of identical (kinase, site, substrate) indices.
        local_rank_estimate (int): Number of groups.
        redundancy_score (np.ndarray): 1 − retained (per entry).
        design_column_norm (np.ndarray): Absolute value of each entry.
    """
    retained_param_mask: np.ndarray;
    group_id: np.ndarray;
    local_rank_estimate: int
    redundancy_score: np.ndarray;
    design_column_norm: np.ndarray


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
