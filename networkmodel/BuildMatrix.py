"""Build transcription-factor and kinase-to-site matrices from interaction tables and index maps; it does not describe planned backends or execute unrelated optimization workflows on import, and it depends on networkmodel.config."""

import re
import multiprocessing as mp

import pandas as pd
from scipy import sparse
from config.logconf import setup_logger
from networkmodel.config import RESULTS_DIR

logger = setup_logger(log_dir=RESULTS_DIR)


def site_key(site: str) -> int:
    """Normalize a phosphorylation site label
    
    Args:
        site: Input value used by this routine.
    
    Returns:
        Computed result from this routine.
    
    Raises:
        ValueError: When inputs are inconsistent or unsupported.
    """
    m = re.search(r"\d+", site)
    if m is None:
        raise ValueError(f"Invalid site format: {site}")
    return int(m.group())


def _build_single_W(args):
    """Handle internal build single W"""
    p, interactions, sites_i, k2i, n_kinases = args

    # Sort sites for consistent row ordering
    sites_i.sort(key=site_key)

    # Filter interactions for this protein
    sub = interactions[interactions["protein"] == p]

    # Map site name -> local row index
    site_map = {s: r for r, s in enumerate(sites_i)}

    rows, cols, data = [], [], []

    for _, r in sub.iterrows():
        # Only add if site and kinase are valid in our index
        if r["psite"] in site_map and r["kinase"] in k2i:
            rows.append(site_map[r["psite"]])
            cols.append(k2i[r["kinase"]])

            # --- CRITICAL FIX: Use the 'alpha' column ---
            # Default to 1.0 if missing, but it should be there from load_data
            # Weight represents the base catalytic efficiency or affinity.
            weight = float(r.get("alpha", 1.0))
            data.append(weight)

    # Use the 'data' list instead of np.ones
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(sites_i), n_kinases))


def build_W_parallel(interactions: pd.DataFrame, idx, n_cores=4) -> sparse.csr_matrix:
    """Build kinase-to-site weight matrices in parallel
    
    Args:
        interactions: Input value used by this routine.
        idx: Input value used by this routine.
        n_cores: Input value used by this routine.
    
    Returns:
        Computed result from this routine.
    """
    logger.info(f"[Model] Building W matrices in parallel using {n_cores} cores...")

    # Prepare tasks
    # interactions df now contains the 'alpha' column from load_data
    tasks = [
        (p, interactions, idx.sites[i], idx.k2i, len(idx.kinases))
        for i, p in enumerate(idx.proteins)
    ]

    if n_cores <= 1:
        W_list = list(map(_build_single_W, tasks))
    else:
        with mp.Pool(n_cores) as pool:
            W_list = pool.map(_build_single_W, tasks)

    logger.info("[Model] Stacking Global W matrix...")
    return sparse.vstack(W_list).tocsr()


def tf_edge_weights(tf_net, tf_beta_map=None):
    """Weight of every TF edge (row order of ``tf_net``): the one rule build_tf_matrix and the weight smoothing share.

    Without a ``sign`` column (tf_sign_source "beta", the legacy reading): α·β(TF), signed by the TF-level β
    (.mx/reports/ALPHA_BETA_review.md: β is a share inside TFOpt's TF activity, so its sign as a mode of regulation is
    an assumption). With a ``sign`` column (tf_sign_source "network" / "none"): sign·α·|β(TF)|, the sign of the edge
    (CollecTRI's mode of regulation, or +1). β of the TF named on the edge (under tf_orphan_policy "proxy" that is the
    proxy's name; N31); 1.0 for a TF without a TF-level β."""
    import numpy as np

    tf_beta_map = tf_beta_map or {}
    if tf_net is None or len(tf_net) == 0:
        return np.zeros(0)
    alpha = (tf_net["alpha"].to_numpy(float) if "alpha" in tf_net.columns else np.ones(len(tf_net)))
    beta = np.array([float(tf_beta_map.get(t, 1.0)) for t in tf_net["tf"]], dtype=float)
    if "sign" in tf_net.columns:
        return tf_net["sign"].to_numpy(float) * alpha * np.abs(beta)
    return alpha * beta


def build_tf_matrix(tf_net, idx, tf_beta_map=None, kin_beta_map=None):
    """The TF regulatory matrix (targets × TFs, both indexed by idx.p2i): weight per edge from tf_edge_weights; edges
    whose TF or target is not in the index are skipped. ``kin_beta_map`` is accepted for older callers and unused."""
    rows, cols, data = [], [], []
    if tf_net is not None and len(tf_net):
        weights = tf_edge_weights(tf_net, tf_beta_map)
        for (tf, target), weight in zip(zip(tf_net["tf"], tf_net["target"]), weights):
            if tf in idx.p2i and target in idx.p2i:
                rows.append(idx.p2i[target])
                cols.append(idx.p2i[tf])
                data.append(float(weight))  # signed: a negative weight acts as repression in the RHS
    return sparse.csr_matrix((data, (rows, cols)), shape=(idx.N, idx.N))
