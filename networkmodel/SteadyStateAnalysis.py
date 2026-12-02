"""Simulate a fitted system to a long time horizon and write steady-state diagnostics.

Entry points: `simulate_until_steady` (mechanistic or PINN simulation with the fit's solver tolerances,
``STEADY_STATE_SOLVER_SETTINGS``, N5), `steady_state_tail_report` (per-protein check, N11) and
`plot_steady_state_all` (plots and tables under ``steady_state_plots/`` and ``steady_state_summary/``). Depends on
`networkmodel.config` and `networkmodel.simulate`.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from networkmodel.config import RESULTS_DIR
from networkmodel.simulate import simulate_diffrax, simulate_pinn_diffrax
from config.logconf import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)


# Solver settings of the 14-day steady-state simulation = the fit's (N5); the dense grid is a SaveAt only.
from networkmodel.config import ODE_ABS_TOL as _ATOL, ODE_MAX_STEPS as _MAXS, ODE_REL_TOL as _RTOL  # noqa: E402

STEADY_STATE_SOLVER_SETTINGS = {"solver_name": "Kvaerno4", "rtol": float(_RTOL), "atol": float(_ATOL),
                                "max_steps": int(_MAXS)}

def _pinn_mode(pinn_config) -> str:
    """Return the PINN mode of ``pinn_config`` in lower case ("off" when there is no config)."""
    if pinn_config is None:
        return "off"
    return str(getattr(pinn_config, "mode", "off")).lower()


def _use_pinn_simulator(theta=None, slices=None, pinn_config=None, pinn_spec=None) -> bool:
    """Return True if the PINN simulator applies: mode "hybrid" or "neuralode", and theta, slices and a spec with neural
    parameters are given.
    """
    mode = _pinn_mode(pinn_config)
    return (
        mode in {"hybrid", "neuralode"}
        and theta is not None
        and slices is not None
        and pinn_spec is not None
        and getattr(pinn_spec, "n_neural_params", 0) > 0
    )


def _is_pure_neuralode(pinn_config) -> bool:
    """Return True if the PINN mode is "neuralode" (neural RHS only)."""
    return _pinn_mode(pinn_config) == "neuralode"

def simulate_until_steady(
    sys,
    t_max=1440.0,
    n_points=1000,
    *,
    theta=None,
    slices=None,
    pinn_config=None,
    pinn_spec=None,
):
    """Simulate the system toward steady state.

    PINN behavior:

    - off       -> mechanistic simulate_diffrax
    - hybrid    -> simulate_pinn_diffrax with mechanistic + neural RHS
    - neuralode -> simulate_pinn_diffrax with neural RHS only

    The PINN simulator is used only when theta, slices and a spec with neural parameters are given. The time grid is 0
    followed by ``n_points - 1`` log-spaced points from 1e-3 to ``t_max``. The finite-difference rate of change over
    the last step is logged.

    Args:
        sys (System): The model system.
        t_max (float): End time.
        n_points (int): Number of output times.
        theta (array | None): Raw parameter vector (PINN modes).
        slices (dict | None): Parameter slices (PINN modes).
        pinn_config (object): PINN configuration (its ``mode``).
        pinn_spec (object): PINN specification.

    Returns:
        tuple: (t_eval, Y) with Y of shape (n_points, n_states).
    """
    t_log = np.logspace(np.log10(1e-3), np.log10(t_max), n_points - 1)
    t_eval = np.concatenate(([0.0], t_log))

    mode = _pinn_mode(pinn_config)

    if _use_pinn_simulator(
        theta=theta,
        slices=slices,
        pinn_config=pinn_config,
        pinn_spec=pinn_spec,
    ):
        logger.info(
            "[SteadyState] Simulating PINN mode=%s for %g minutes...",
            mode,
            float(t_max),
        )

        Y = simulate_pinn_diffrax(
            sys=sys,
            theta=theta,
            slices=slices,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
            t_eval=t_eval,
            rtol=STEADY_STATE_SOLVER_SETTINGS["rtol"],
            atol=STEADY_STATE_SOLVER_SETTINGS["atol"],
            max_steps=STEADY_STATE_SOLVER_SETTINGS["max_steps"],
        )
    else:
        logger.info("[SteadyState] Simulating mechanistic system for %g minutes...", float(t_max))

        Y = simulate_diffrax(
            sys,
            t_eval,
            rtol=STEADY_STATE_SOLVER_SETTINGS["rtol"],
            atol=STEADY_STATE_SOLVER_SETTINGS["atol"],
            max_steps=STEADY_STATE_SOLVER_SETTINGS["max_steps"],
        )

    # Use finite difference for all modes. This avoids calling sys.rhs,
    # which is mechanistic-only and wrong for PINN/neuralode.
    dt = t_eval[-1] - t_eval[-2]
    dist = np.linalg.norm(Y[-1] - Y[-2])
    rate = dist / max(dt, 1e-12)

    logger.info("[SteadyState] Final finite-difference rate of change: %.2e", rate)
    logger.info("[SteadyState] Simulate until steady-state [Done].")

    return t_eval, Y


def steady_state_tail_report(Y, idx, window=10, tol=1e-4):
    """Per-protein steady-state check for the post-fit log (N11).

    ``Y`` has shape (n_times, n_states) as returned by :func:`simulate_until_steady`. For each protein the
    check uses that protein's own states (RNA and all protein states) over the last ``window`` time points:
    rel_tail_change = max over those states of (max - min) / (|final| + 1e-12); reached = rel < tol.

    Args:
        Y (array-like): Trajectory, shape (n_times, n_states).
        idx (Index): Network index (``proteins``, ``offset_y``, ``n_states``, ``n_sites``).
        window (int): Number of final time points.
        tol (float): Threshold on rel_tail_change.

    Returns:
        list[dict]: Per protein: protein, reached, rel_tail_change, final_total_protein.
    """
    from networkmodel.config import MODEL

    Y = np.asarray(Y, dtype=np.float64)
    w = max(1, min(int(window), Y.shape[0]))
    report = []
    for i, protein in enumerate(idx.proteins):
        st = int(idx.offset_y[i])
        n_prot = int(idx.n_states[i]) if int(MODEL) == 2 else 1 + int(idx.n_sites[i])
        tail = Y[-w:, st: st + 1 + n_prot]
        rel = float(np.max((tail.max(axis=0) - tail.min(axis=0)) / (np.abs(tail[-1]) + 1e-12)))
        report.append({"protein": protein, "reached": rel < tol, "rel_tail_change": rel,
                       "final_total_protein": float(Y[-1, st + 1: st + 1 + n_prot].sum())})
    return report


def plot_steady_state_all(t, Y, sys, idx, output_dir, *, pinn_config=None):
    """Write steady-state diagnostic plots and tables.

    Writes one dynamics plot per protein to ``<output_dir>/steady_state_plots/`` and, to
    ``<output_dir>/steady_state_summary/``, the |dy/dt| at the final time (the JAX RHS of the fit; a finite difference
    in pure NeuralODE mode), per-protein phospho fractions and, except in pure NeuralODE mode, kinase-drive, dominant
    kinase and S_all summaries.

    Args:
        t (array-like): Times.
        Y (array-like): Trajectory, shape (n_times, n_states).
        sys (System): The model system (``kin``, ``c_k``, ``W_global``).
        idx (Index): Network index.
        output_dir (str): Output folder.
        pinn_config (object): PINN configuration (its ``mode``).
    """
    save_dir = os.path.join(output_dir, "steady_state_plots")
    os.makedirs(save_dir, exist_ok=True)
    mode = _pinn_mode(pinn_config)
    pure_neuralode = _is_pure_neuralode(pinn_config)
    logger.info(f"[Plot] Saving plots for {len(idx.proteins)} proteins to: {save_dir}/")

    # Iterate over every protein to generate individual dynamics plots
    for i, p_name in enumerate(idx.proteins):
        st = idx.offset_y[i]

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        ax_rna, ax_prot, ax_phos = axes

        # 1. RNA Dynamics (State index: st)
        ax_rna.plot(t, Y[:, st], color='#1f77b4', linewidth=2)
        ax_rna.set_title(f"{p_name} RNA")
        ax_rna.set_ylabel("Conc (a.u.)")

        # 2. Protein & Phospho Dynamics
        # st + 1 = Unphosphorylated protein
        # st + 2 ... st + 2 + ns = Phosphorylated states (if any)
        p_unphos = Y[:, st + 1]
        ns = idx.n_sites[i]

        if ns > 0:
            # Sum all phospho states to get total phosphorylated protein
            p_phos_states = Y[:, st + 2: st + 2 + ns]
            total_phos = np.sum(p_phos_states, axis=1)
            total_prot = p_unphos + total_phos

            # Plot Total Phospho and individual site trajectories
            ax_phos.plot(t, total_phos, color='#d62728', linewidth=2, label="Total Phospho")
            for j in range(ns):
                site_name = idx.sites[i][j]
                ax_phos.plot(t, p_phos_states[:, j], linestyle="--", alpha=0.6, label=site_name)
            ax_phos.legend(fontsize=6)
        else:
            total_prot = p_unphos
            ax_phos.text(0.5, 0.5, "No Phospho Sites", ha='center', transform=ax_phos.transAxes, fontsize=10)

        # 3. Total Protein Dynamics (Unphos + Sum(Phos))
        ax_prot.plot(t, total_prot, color='#2ca02c', linewidth=2)
        ax_prot.set_title(f"{p_name} Protein")

        # Styling
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("Time (min)")
            if t[-1] > 100:  # Log scale for long times
                ax.set_xscale("symlog", linthresh=10.0)

        plt.suptitle(f"Dynamics: {p_name}", fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{p_name}_dynamics.png"), dpi=300)
        plt.close(fig)
        logger.info(f"[Plot] Steady-state plot for {p_name} saved to: {save_dir}/")

    # ============================================================
    # EXTRA STEADY-STATE SUMMARIES (uses sys)
    # ============================================================
    summary_dir = os.path.join(output_dir, "steady_state_summary")
    os.makedirs(summary_dir, exist_ok=True)

    y_last = Y[-1].astype(float, copy=False)
    t_last = float(t[-1])

    # ---- (A) convergence diagnostic: dy at final time
    # Compute the exact derivative at the final point. Ideally close to 0.
    if pure_neuralode:
        if len(t) >= 2:
            dt_last = float(t[-1] - t[-2])
            dy_last = (Y[-1] - Y[-2]) / max(dt_last, 1e-12)
        else:
            dy_last = np.zeros_like(y_last)

        abs_dy = np.abs(dy_last)
    else:
        # JAX RHS used by the fit (N10); the legacy numba System.rhs squashed the TF input twice.
        from networkmodel.simulate import jax_rhs_value
        dy_last = jax_rhs_value(sys, t_last, y_last)
        abs_dy = np.abs(dy_last)

    plt.figure(figsize=(10, 5))
    plt.hist(abs_dy[np.isfinite(abs_dy)], bins=100)
    plt.xlabel("|dy/dt| at final time")
    plt.ylabel("Count")
    plt.title("Steady-state convergence diagnostic (all states)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_dy_hist.png"), dpi=300)
    plt.close()

    # Export top 200 states that are still moving (largest derivatives)
    topk = 200 if abs_dy.size > 200 else abs_dy.size
    top_idx = np.argsort(abs_dy)[-topk:][::-1]
    pd.DataFrame({"state_index": top_idx, "abs_dy": abs_dy[top_idx], "dy": dy_last[top_idx]}).to_csv(
        os.path.join(summary_dir, "steady_state_top_dy.csv"), index=False
    )

    # ---- (B) per-protein phospho fraction at steady state
    # Calculate P_phos / (P_total) for every protein
    rows = []
    eps = 1e-12
    for i, p in enumerate(idx.proteins):
        st = idx.offset_y[i]
        R = y_last[st]
        P0 = y_last[st + 1]
        ns = int(idx.n_sites[i]) if hasattr(idx, "n_sites") else 0
        if ns > 0:
            Pph = float(np.sum(y_last[st + 2: st + 2 + ns]))
        else:
            Pph = 0.0
        Ptot = float(P0 + Pph)
        frac = Pph / (Ptot + eps)
        rows.append((p, R, P0, Pph, Ptot, frac, ns))

    df_ss = pd.DataFrame(rows, columns=["protein", "R_ss", "P_unphos_ss", "P_phos_ss", "P_total_ss", "phos_fraction",
                                        "n_sites"])
    df_ss["time"] = float(np.asarray(t, dtype=float)[-1])  # the final time the values are taken at (run bundle)
    df_ss.to_csv(os.path.join(summary_dir, "steady_state_protein_summary.csv"), index=False)

    # plot top phospho-fractions
    df_top = df_ss.sort_values("phos_fraction", ascending=False).head(50)
    plt.figure(figsize=(12, 6))
    plt.bar(df_top["protein"].astype(str), df_top["phos_fraction"].values)
    plt.xticks(rotation=90, fontsize=7)
    plt.ylabel("Phospho fraction at steady state")
    plt.title("Top 50 proteins by phospho fraction (steady state)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_top_phos_fraction.png"), dpi=300)
    plt.close()

    if pure_neuralode:
        logger.info(
            "[SteadyState] Skipping kinase-drive and S_all steady-state summaries "
            "for pure NeuralODE mode; no mechanistic kinase RHS is active."
        )
    else:
        # ---- (C) kinase -> phosphorylation drive at steady state
        # Kt: Vector of active kinase concentrations at t_last.
        # W_global: The sparse interaction matrix (Site_i <- Kinase_k).
        Kt = sys.kin.eval(t_last) * sys.c_k  # (n_kinases,)
        W = sys.W_global.tocoo()

        # Calculate contribution per edge: Edge_Weight * Kinase_Concentration
        edge_contrib = W.data * Kt[W.col]

        # Sum contributions by kinase column to see global "Drive" of each kinase.
        nK = len(idx.kinases)
        kin_sum = np.zeros(nK, dtype=float)
        np.add.at(kin_sum, W.col, edge_contrib)

        df_kin = pd.DataFrame({"kinase": idx.kinases, "Kt": Kt, "phospho_drive_sum": kin_sum})
        df_kin = df_kin.sort_values("phospho_drive_sum", ascending=False)
        df_kin.to_csv(os.path.join(summary_dir, "steady_state_kinase_drive.csv"), index=False)

        # plot top 30 kinases by drive
        dfk_top = df_kin.head(30)
        plt.figure(figsize=(12, 6))
        plt.bar(dfk_top["kinase"].astype(str), dfk_top["phospho_drive_sum"].values)
        plt.xticks(rotation=90, fontsize=7)
        plt.ylabel("Σ (W_ik * Kt_k) across all sites")
        plt.title("Top 30 kinases by global phosphorylation drive (steady state)")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, "steady_state_top_kinase_drive.png"), dpi=300)
        plt.close()

        # ---- (C2) Dominant kinase per site (argmax of W_ik * Kt_k)
        # For each site (row in W), find which kinase (column) contributes the most.

        n_sites_total = sys.W_global.shape[0]
        best_val = np.full(n_sites_total, -np.inf, dtype=float)
        best_k = np.full(n_sites_total, -1, dtype=np.int32)

        # track 2nd best for dominance ratio (useful to see if there's competition)
        second_val = np.full(n_sites_total, -np.inf, dtype=float)

        # Iterate COO edges once; update best/second best per row efficiently
        for r, c, v in zip(W.row, W.col, edge_contrib):
            if v > best_val[r]:
                second_val[r] = best_val[r]
                best_val[r] = v
                best_k[r] = c
            elif v > second_val[r]:
                second_val[r] = v

        # Build readable site labels: PROTEIN_PSITE
        site_labels = []
        for i, p in enumerate(idx.proteins):
            for s in idx.sites[i]:
                site_labels.append(f"{p}_{s}")
        site_labels = np.asarray(site_labels, dtype=object)

        # Guard: if W has extra rows (padding), add generic labels
        if site_labels.size < n_sites_total:
            pad = np.array([f"site_{i}" for i in range(site_labels.size, n_sites_total)], dtype=object)
            site_labels = np.concatenate([site_labels, pad], axis=0)

        # Dominance ratio: best / (second best + eps)
        # High ratio = One kinase rules the site. Ratio ~1 = Strong competition.
        eps = 1e-12
        dom_ratio = best_val / (second_val + eps)

        # Create table for dominant kinase per site
        df_dom = pd.DataFrame({
            "site": site_labels[:n_sites_total],
            "dominant_kinase": np.where(best_k >= 0, np.asarray(idx.kinases, dtype=object)[best_k], None),
            "dominant_contrib": best_val,
            "second_contrib": second_val,
            "dominance_ratio": dom_ratio
        })

        # Drop sites with no incoming edges (-inf)
        df_dom = df_dom.replace([np.inf, -np.inf], np.nan).dropna(subset=["dominant_kinase", "dominant_contrib"])
        df_dom.to_csv(os.path.join(summary_dir, "steady_state_dominant_kinase_per_site.csv"), index=False)

        # Count: how many sites each kinase dominates (Coverage metric)
        dom_counts = df_dom["dominant_kinase"].value_counts().reset_index()
        dom_counts.columns = ["kinase", "n_sites_dominated"]
        dom_counts.to_csv(os.path.join(summary_dir, "steady_state_dominant_kinase_counts.csv"), index=False)

        # Plot top 30 by dominated-site count
        topN = dom_counts.head(30)
        plt.figure(figsize=(12, 6))
        plt.bar(topN["kinase"].astype(str), topN["n_sites_dominated"].values)
        plt.xticks(rotation=90, fontsize=7)
        plt.ylabel("# sites where kinase is dominant")
        plt.title("Top 30 kinases by dominant-site count (steady state)")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, "steady_state_top_dominant_kinase_counts.png"), dpi=300)
        plt.close()

        # Optional: most strongly dominated sites (largest dominance ratio)
        df_dom_strong = df_dom.sort_values("dominance_ratio", ascending=False).head(100)
        df_dom_strong.to_csv(os.path.join(summary_dir, "steady_state_most_dominated_sites_top100.csv"), index=False)

        logger.info(
            f"[Plot] Dominant-kinase-per-site exported: "
            f"{len(df_dom)} sites with edges, {dom_counts.shape[0]} kinases represented."
        )

        # ---- (C3) Kinase activity vs global phosphorylation drive (scatter + labels)
        # Compares:
        # X-axis: Kt (how much active kinase is present)
        # Y-axis: Drive (how much that kinase actually phosphorylates based on W)

        df_sc = df_kin.copy()
        df_sc["kinase"] = df_sc["kinase"].astype(str)

        eps = 1e-12
        # Mismatch metric: High Kt but low drive suggests a "lazy" or specific kinase
        df_sc["mismatch"] = df_sc["Kt"] / (df_sc["phospho_drive_sum"] + eps)

        # Identify interesting kinases to label on the plot
        top_n_drive = 15
        top_n_kt = 15
        top_n_mismatch = 10  # set 0 to disable

        drive_set = set(df_sc.nlargest(top_n_drive, "phospho_drive_sum")["kinase"].tolist())
        kt_set = set(df_sc.nlargest(top_n_kt, "Kt")["kinase"].tolist())
        mismatch_set = set()
        if top_n_mismatch > 0:
            # only consider kinases with non-trivial Kt to avoid noise
            mismatch_set = set(df_sc[df_sc["Kt"] > 1e-6].nlargest(top_n_mismatch, "mismatch")["kinase"].tolist())

        label_set = drive_set | kt_set | mismatch_set

        plt.figure(figsize=(9, 7))
        plt.scatter(df_sc["Kt"].values, df_sc["phospho_drive_sum"].values, alpha=0.7, edgecolors="black", linewidths=0.3)

        plt.xlabel("Kinase activity Kt at steady state")
        plt.ylabel("Global phosphorylation drive Σ(W_ik * Kt_k)")
        plt.title("Kinase activity vs phosphorylation drive (steady state)")

        # annotate with de-duplication
        for _, r in df_sc[df_sc["kinase"].isin(label_set)].iterrows():
            x = float(r["Kt"])
            y = float(r["phospho_drive_sum"])
            lab = r["kinase"]

            plt.annotate(
                lab,
                (x, y),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="gray", alpha=0.8)
            )

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, "steady_state_kinase_Kt_vs_drive.png"), dpi=300)
        plt.close()

        # Save the labeled sets for traceability
        pd.DataFrame({"kinase": sorted(list(drive_set))}).to_csv(
            os.path.join(summary_dir, "steady_state_labels_top_drive.csv"), index=False
        )
        pd.DataFrame({"kinase": sorted(list(kt_set))}).to_csv(
            os.path.join(summary_dir, "steady_state_labels_top_Kt.csv"), index=False
        )
        if top_n_mismatch > 0:
            pd.DataFrame({"kinase": sorted(list(mismatch_set))}).to_csv(
                os.path.join(summary_dir, "steady_state_labels_top_mismatch.csv"), index=False
            )

        logger.info(
            f"[Plot] Saved kinase Kt vs drive scatter with labels: "
            f"{len(drive_set)} (top drive) + {len(kt_set)} (top Kt) + {len(mismatch_set)} (mismatch) "
            f"-> {len(label_set)} unique labels."
        )

        # ---- (D) S_all distribution at steady state (site-wise phosphorylation propensity)
        # S_all = W * Kt. Represents the total pseudo-first-order rate constant for every site.
        S_all = sys.W_global.dot(Kt)  # (total_sites,)
        pd.DataFrame({"S_all": S_all}).to_csv(os.path.join(summary_dir, "steady_state_S_all.csv"), index=False)

        plt.figure(figsize=(10, 5))
        plt.hist(S_all[np.isfinite(S_all)], bins=100)
        plt.xlabel("S_all (site phosphorylation rate constant)")
        plt.ylabel("Count")
        plt.title("Distribution of site phosphorylation drive S_all (steady state)")
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, "steady_state_S_all_hist.png"), dpi=300)
        plt.close()

        logger.info(f"[Plot] Steady-state summary saved to: {summary_dir}")

        logger.info("[Plot] Simulate until steady-state [Done].")
