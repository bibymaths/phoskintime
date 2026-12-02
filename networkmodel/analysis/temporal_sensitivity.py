#!/usr/bin/env python

"""
Temporal Sensitivity Analysis Script

This script performs global sensitivity analysis (GSA) on a mechanistic model to identify the most influential parameters.
It uses the SALib library for Sobol' indices and Saltelli sampling to quantify parameter importance.

For every protein of the run, the varied parameters are ``c_k`` of every kinase and ``E_i`` of every protein listed
as a TF in the model's TF edges, each uniform in 0.5 to 1.5 times its fitted value; the output is the protein's
predicted fold change at 0, 5, 15, 30, 60, 90 and 120 min. One HTML heatmap of the total-order indices (top 20
parameters) per protein is written to ``<results-dir>/global_sensitivity_analysis/gsa_<protein>.html``.

Entry points: ``main`` (command line), ``run_full_gsa``, ``plot_temporal_heatmap``.

Usage: ``pixi run phoskintime analyze temporal --results-dir results --samples 128``

License: BSD-3-Clause
Author: Abhinav Mishra
"""

import argparse
import os
import numpy as np
import pandas as pd
import multiprocessing as mp
from pathlib import Path

from SALib.analyze import sobol
from SALib.sample import saltelli
import plotly.express as px

from networkmodel.simulate import simulate_and_measure

from config.logconf import setup_logger

logger = setup_logger()


# --- 1. DATA LOADING HELPER ---
def setup_gsa_system(results_dir):
    """The fitted System of the run in ``results_dir``: its own network (inputs, KinOpt/TFOpt weights, data scaling,
    tf_orphan_policy, weight smoothing) built by the same code as the fit's rebuild, with its fitted parameters
    (networkmodel.PosteriorObjective.load_run_system; DECISIONS_S6 3c). Returns (System, Index, the model's TF edges).

    Args:
        results_dir: Run folder.

    Returns:
        tuple: The fitted system, its index and the model's TF edge table (may be ``None``).
    """
    from networkmodel.PosteriorObjective import load_run_system

    net = load_run_system(results_dir)
    logger.info(f"[Setup] Network of the run: tf_orphan_policy {net.tf_info['policy']}, "
                f"{len(net.df_tf_model) if net.df_tf_model is not None else 0} TF edges, {len(net.idx.proteins)} proteins")
    return net.sys, net.idx, net.df_tf_model


# --- 2. WORKER & ANALYSIS ---
def temporal_gsa_worker(args):
    """
    Runs a single simulation for a specific parameter set (Saltelli sample).

    Sets the sampled ``ck_<kinase>`` and ``Ei_<protein>`` values on the system (in place) and simulates it.

    Args:
        args (tuple): ``(system, index, sampled values, parameter names, target protein, time grid)``.

    Returns:
        np.ndarray: The target protein's ``pred_fc`` at the grid times, or zeros if the simulation gives no complete
        trajectory for it.
    """
    sys, idx, x_values, param_names, target_protein, time_grid = args

    # Copy current parameters to modify them
    new_ck = np.array(sys.c_k)
    new_Ei = np.array(sys.E_i)

    # Map the sampled values (x_values) back to the system parameters
    for val, name in zip(x_values, param_names):
        if name.startswith("ck_"):
            new_ck[idx.k2i[name.replace("ck_", "")]] = val
        elif name.startswith("Ei_"):
            new_Ei[idx.p2i[name.replace("Ei_", "")]] = val

    # Update system with new perturbed parameters
    sys.update(c_k=new_ck, E_i=new_Ei, A_i=sys.A_i, B_i=sys.B_i,
               C_i=sys.C_i, D_i=sys.D_i, Dp_i=sys.Dp_i, tf_scale=sys.tf_scale)

    # Run simulation
    dfp, _, _ = simulate_and_measure(sys, idx, time_grid, [], [])

    # Extract trajectory for the target protein
    if dfp is not None and not dfp.empty:
        # Ensure we get the values sorted by time
        res = dfp[dfp['protein'] == target_protein].sort_values('time')['pred_fc'].values
        if len(res) == len(time_grid):
            return res

    # Fallback if simulation fails or protein missing
    return np.zeros(len(time_grid))


def run_full_gsa(sys, idx, df_tf, target_protein, n_samples=128):
    """
    Performs Sobol sensitivity analysis for a single target protein.

    Saltelli sampling without second-order terms; simulations run in a process pool with ``os.cpu_count() - 1``
    workers (at least 1).

    Args:
        sys: Fitted system.
        idx: Model index.
        df_tf (pd.DataFrame): TF edges with a ``tf`` column (selects the varied ``E_i``).
        target_protein (str): Protein whose predicted fold change is the output.
        n_samples (int): Saltelli base sample size.

    Returns:
        tuple: A list with one entry per time point (``time``, total-order indices ``ST``, parameter ``names``) and
        the SALib problem definition.
    """
    time_grid = [0.0, 5.0, 15.0, 30.0, 60.0, 90.0, 120.0]
    param_names = []
    bounds = []

    # 1. Define Problem (Parameters to vary)
    # Vary Kinase Activities (c_k)
    for k in idx.kinases:
        val = sys.c_k[idx.k2i[k]]
        param_names.append(f"ck_{k}")
        bounds.append([val * 0.5, val * 1.5])  # +/- 50%

    # Vary TF Efficacies (E_i) - Only for proteins that act as TFs
    for p in idx.proteins:
        if p in df_tf['tf'].values:
            val = sys.E_i[idx.p2i[p]]
            param_names.append(f"Ei_{p}")
            bounds.append([val * 0.5, val * 1.5])  # +/- 50%

    problem = {'num_vars': len(param_names), 'names': param_names, 'bounds': bounds}

    # 2. Generate Samples
    # Note: calc_second_order=False saves computation time (N * (D + 2))
    param_values = saltelli.sample(problem, n_samples, calc_second_order=False)

    # 3. Run Simulations in Parallel
    tasks = [(sys, idx, x, param_names, target_protein, time_grid) for x in param_values]

    # Determine safe core count
    n_cores = max(1, os.cpu_count() - 1)

    with mp.Pool(processes=n_cores) as pool:
        Y_trajectories = np.array(pool.map(temporal_gsa_worker, tasks))

    # 4. Analyze Sensitivity per Time Point
    temporal_results = []
    for t_idx, t in enumerate(time_grid):
        # Y_trajectories shape: (n_samples, n_time_points)
        # We analyze the column corresponding to the current time point
        Si = sobol.analyze(problem, Y_trajectories[:, t_idx], calc_second_order=False)
        temporal_results.append({'time': t, 'ST': Si['ST'], 'names': param_names})

    return temporal_results, problem


# --- 3. PLOTTING ---
def plot_temporal_heatmap(temporal_results, target_protein, output_dir):
    """
    Generates and saves a heatmap of Total Sensitivity Indices (ST).

    Negative indices are shown as 0; only the 20 parameters with the largest maximum index are plotted.

    Args:
        temporal_results (list): First element of the result of ``run_full_gsa``.
        target_protein (str): Protein name (title and file name).
        output_dir (Path): Output folder.

    Returns:
        Path: The written ``gsa_<protein>.html``.
    """
    data = []
    for entry in temporal_results:
        t = entry['time']
        for name, st_val in zip(entry['names'], entry['ST']):
            data.append({'Time (min)': t, 'Parameter': name, 'ST': max(0, st_val)})

    df = pd.DataFrame(data)

    # Filter for top 20 most influential parameters to keep plot readable
    top_params = df.groupby('Parameter')['ST'].max().nlargest(20).index
    df_pivot = df[df['Parameter'].isin(top_params)].pivot(index='Parameter', columns='Time (min)', values='ST')

    fig = px.imshow(
        df_pivot,
        color_continuous_scale='Viridis',
        aspect="auto",
        title=f"Temporal Sensitivity (ST) Drivers for {target_protein}",
        labels=dict(x="Time (min)", y="Parameter", color="Total Sensitivity")
    )

    filename = output_dir / f"gsa_{target_protein}.html"
    fig.write_html(str(filename))
    return filename


def main(argv=None):
    """Command-line entry point (``--results-dir``, ``--out``, ``--samples``): run the analysis for every protein of the
    run. The heatmaps ``gsa_<protein>.html`` and ``record.json`` go to ``--out`` (default
    ``<run>/analysis/temporal/``; any other folder must lie outside every run folder, D2 P6: the run is not changed).

    Errors (missing folder, failed rebuild, a failed protein) are logged; the function then returns or continues
    with the next protein.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Run Global Sensitivity Analysis (GSA) for all proteins.")
    parser.add_argument("--results-dir", required=True, help="Directory containing fitted model parameters.")
    parser.add_argument("--samples", type=int, default=128,
                        help="Number of samples for Saltelli sequence (default: 128).")
    parser.add_argument("--out", default=None, help="output folder (default: <run>/analysis/temporal)")
    args = parser.parse_args(argv)

    from common.posthoc import PostHoc

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        logger.error(f"Results directory does not exist: {results_dir}")
        return
    try:
        ph = PostHoc("temporal", runs=[results_dir], out=args.out, settings={"samples": args.samples})
    except ValueError as exc:
        parser.error(str(exc))
    with ph:
        _run_all(results_dir, ph.dir, args.samples, ph)


def _run_all(results_dir: Path, gsa_dir: Path, samples: int, ph) -> None:
    """The analysis of every protein of the run in ``results_dir``, written to ``gsa_dir`` (see ``main``)."""
    logger.info(f"Output directory: {gsa_dir}")

    # 2. Reconstruct System
    logger.info("Reconstructing system from parameters...")
    try:
        sys_obj, idx, df_tf_clean = setup_gsa_system(results_dir)
    except Exception as e:
        logger.error(f"Failed to setup system: {e}")
        ph.error = f"failed to set up the system: {e!r}"
        return

    proteins = idx.proteins
    total_proteins = len(proteins)
    logger.info(f"Starting GSA for {total_proteins} proteins. Samples per protein: {samples}")

    # 3. Run GSA Sequentially for all Proteins
    for i, protein in enumerate(proteins):
        logger.info(f"[{i + 1}/{total_proteins}] Running GSA for {protein}...")

        try:
            results, _ = run_full_gsa(
                sys=sys_obj,
                idx=idx,
                df_tf=df_tf_clean,
                target_protein=protein,
                n_samples=samples
            )

            saved_path = plot_temporal_heatmap(results, protein, gsa_dir)
            logger.info(f"    Saved plot to {saved_path.name}")

        except Exception as e:
            logger.error(f"    Failed GSA for {protein}: {e}")
            ph.result.setdefault("failed_proteins", {})[str(protein)] = repr(e)

    logger.info("✅ Global Sensitivity Analysis complete for all proteins.")


if __name__ == "__main__":
    # Ensure safe multiprocessing on different OSs
    try:
        mp.set_start_method("fork", force=True)
    except Exception:
        pass
    main()
