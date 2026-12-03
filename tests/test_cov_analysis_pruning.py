"""networkpruning: the empty and fallback paths."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phoskintime import common
import phoskintime.common.results  # noqa: F401
from phoskintime.networkpruning import NetworkPreprocessingConfig, preprocess_network
from phoskintime.networkpruning.api import detect_motifs
from phoskintime.networkpruning.kernels import identifiability_kernel, top_k_keep


def _net():
    return pd.DataFrame({"protein": ["B", "C", "C"], "psite": ["S1", "S2", "S3"], "kinase": ["A", "B", "A"],
                         "alpha": [1.0, 1.0, 1.0]})


def test_motifs_without_the_encoded_network_use_the_raw_ids():
    res = preprocess_network(_net(), config=NetworkPreprocessingConfig(prune_self_loops=False))
    raw = detect_motifs(res.pruned, NetworkPreprocessingConfig(), encoded=None)
    assert raw.node_labels == ()
    # kinase ids and substrate ids are then two namespaces used as one: every row is a triangle of those ids
    edges = set(zip(res.pruned.kinase_ids.tolist(), res.pruned.substrate_ids.tolist()))
    for a, b, c in zip(raw.node_a.tolist(), raw.node_b.tolist(), raw.node_c.tolist()):
        assert {(a, b), (b, c), (a, c)} <= edges


def test_identifiability_of_no_entries():
    retained, gid, norms, redundancy = identifiability_kernel(np.zeros((0, 3), int), np.zeros(0))
    assert retained.size == gid.size == norms.size == redundancy.size == 0 and gid.dtype == np.int32


def test_top_k_keeps_the_best_of_the_kept_only():
    keep = np.array([True, False, True, True, True])
    score = np.array([1.0, 9.0, 3.0, 3.0, 2.0])
    assert list(top_k_keep(keep, score, 2)) == [False, False, True, True, False]
    assert list(top_k_keep(keep, score, 1)) == [False, False, True, False, False]  # stable on ties
    assert top_k_keep(keep, score, None) is not None and list(top_k_keep(keep, score, 10)) == list(keep)


def test_exports_fall_back_to_plain_folders(tmp_path, monkeypatch):
    def refuse(_):
        raise OSError("no result directory")

    monkeypatch.setattr(common.results, "ensure_result_dir", refuse)
    res = preprocess_network(_net(), output_dir=tmp_path,
                             config=NetworkPreprocessingConfig(prune_self_loops=False, export_csv=True,
                                                               export_sparse_tensor=True, generate_plots=True,
                                                               output_subdir="np"))
    summary = json.loads((tmp_path / "np" / "summary_statistics.json").read_text())
    assert summary == res.summary
    retained = pd.read_csv(tmp_path / "np" / "retained_triplets.csv")
    assert len(retained) == res.summary["n_retained"] and set(retained["kinase"]) <= {"A", "B"}
    assert (tmp_path / "np" / "plots" / "retained_vs_removed_triplets.png").is_file()
