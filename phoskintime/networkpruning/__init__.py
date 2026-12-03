"""Kinase-network pruning (hyperedge preprocessing) before the network model is built.

The kinase -> (substrate, site) edges are encoded as integer triplets, scored, pruned by score, support, self-loops
and (optionally) missing observations, stored as a sparse tensor, and summarised by feed-forward motifs and simple
identifiability diagnostics. Entry points: ``preprocess_network`` and ``preprocess_networkmodel_frames``; the steps
``discover_hyperedges``, ``prune_triplets``, ``build_sparse_theta``, ``detect_motifs`` and
``preprocess_identifiability``; the data classes in ``phoskintime.networkpruning.dataclasses``.
"""
from .dataclasses import *
from .api import preprocess_network, preprocess_networkmodel_frames, discover_hyperedges, prune_triplets, detect_motifs, \
    build_sparse_theta, preprocess_identifiability
