import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from protwise.knockout import apply_knockout, generate_knockout_combinations
from config.constants import ODE_MODEL, get_param_names, generate_labels, OUT_DIR, SENSITIVITY_ANALYSIS, \
    SENSITIVITY_SEED
from protwise.models.diagram import illustrate
from protwise.paramest.toggle import estimate_parameters
from protwise.sensitivity import sensitivity_analysis
from protwise.models import solve_ode
from protwise.plotting import Plotter
from config.logconf import setup_logger

logger = setup_logger()


def process_gene(
        gene,
        protein_data,
        kinase_data,
        mrna_data,
        time_points,
        bounds,
        out_dir=OUT_DIR,
        seed=SENSITIVITY_SEED,
        drive_inputs=None,
):
    """
    Process a single gene by estimating its parameters and generating plots.

    ``drive_inputs`` (KNOWN_ISSUES P10): a protwise.models.kinase_drive.ProtwiseDriveInputs when
    ``[ode] kinase_drive = "kinopt"``; None (default, "constant") runs the legacy constant-input model unchanged.

    Args:
        gene (str): Gene name.
        protein_data (pd.DataFrame): DataFrame containing protein-only data.
        kinase_data (pd.DataFrame): DataFrame containing kinase data.
        mrna_data (pd.DataFrame): DataFrame containing mRNA data.
        time_points (list): List of time points for the experiment.
        bounds (tuple): Bounds for parameter estimation.
        out_dir (str, optional): Output directory for saving results. Defaults to OUT_DIR.

    Returns:
        - gene: The gene being processed.
        - estimated_params: Estimated parameters for the gene.
        - model_fits: Model fits for the gene.
        - seq_model_fit: Sequential model fit for the gene.
        - errors: Error metrics (MSE, MAE).
        - final_params: Final estimated parameters.
        - param_df: DataFrame of estimated parameters.
        - gene_psite_data: Dictionary of gene-specific data.
        - psite_labels: Labels for phosphorylation sites.
        - pca_result: PCA result for the gene.
        - ev: Explained variance for PCA.
        - tsne_result: t-SNE result for the gene.
        - perturbation_analysis: Sensitivity analysis results.
        - perturbation_curves_params: Trajectories with parameters for sensitivity analysis.
        - knockout_results: Dictionary of knockout results.
        - regularization: Regularization value used in parameter estimation.

    """
    # Extract protein data
    protein_data = protein_data[protein_data['Psite'].isna() & (protein_data['GeneID'] == gene)]

    # Extract protein-group phospho data
    gene_data = kinase_data[kinase_data['Gene'] == gene]

    # Extract mRNA data
    rna_data = mrna_data[mrna_data['mRNA'] == gene]

    # Get the number of phosphorylation sites
    num_psites = gene_data.shape[0]

    # Get the residue and position values
    psite_values = gene_data['Psite'].values

    Pr_data = protein_data.iloc[:, 2:].values

    # Get the FC value for TIME_POINTS
    P_data = gene_data.iloc[:, 2:].values

    # Get the FC value for TIME_POINTS_RNA
    R_data = rna_data.iloc[:, 1:].values

    # Initial conditions. Round 2 item 13: per species, measured t0 value, else the ic_policy (default: the model's steady state from the
    # current parameters, computed inside the objective). The numeric y0 at the final parameters is used afterwards.
    from config.constants import IC_POLICY
    from protwise.models.diffrax_solver import _canonical_model_name
    from protwise.steady.initdata import InitialCondition

    ic = InitialCondition(gene, _canonical_model_name(ODE_MODEL), num_psites, Pr_data, P_data, policy=IC_POLICY)
    init_cond = ic

    # Optional time-varying kinase drive (KNOWN_ISSUES P10). With drive_inputs None (the default "constant") no
    # keyword is added to any call below, so the legacy calls are made exactly as before.
    drive, drive_report, drive_kw = None, None, {}
    if drive_inputs is not None:
        drive, drive_report = drive_inputs.for_gene(gene, psite_values)
        if drive is not None:
            drive_kw = {"drive": drive}
        logger.info(f"[{gene}]      Kinase drive: {drive_report['counts']['sites_driven']} of {num_psites} site(s) "
                    f"driven by {len(drive_report.get('kinases', []))} kinase series")

    logger.info(f"[{gene}]      Fitting to data...")

    # Estimate parameters
    model_fits, estimated_params, seq_model_fit, errors, regularization_val, opt_info = estimate_parameters(
        gene, Pr_data, P_data, R_data, init_cond, num_psites, time_points, bounds, **drive_kw
    )

    # Error Metrics
    _obs = np.concatenate((R_data.flatten(), Pr_data.flatten(), P_data.flatten())).astype(np.float64)
    _fin = np.isfinite(_obs)
    if _fin.all():
        mse = mean_squared_error(_obs, seq_model_fit.flatten())
        mae = mean_absolute_error(_obs, seq_model_fit.flatten())
    else:  # P8: metrics over the finite (unmasked) targets only
        mse = mean_squared_error(_obs[_fin], seq_model_fit.flatten()[_fin])
        mae = mean_absolute_error(_obs[_fin], seq_model_fit.flatten()[_fin])
    masked_targets = {"mrna": int(np.isnan(np.asarray(R_data, float)).sum()),
                      "protein": int(np.isnan(np.asarray(Pr_data, float)).sum()),
                      "phospho": int(np.isnan(np.asarray(P_data, float)).sum())}

    logger.info("           --------------------------------")
    logger.info(f"[{gene}]      MSE: {mse:.4f} | MAE: {mae:.4f}")
    logger.info("           --------------------------------")

    # Solve Full ODE with Final Params
    final_params = np.asarray(estimated_params[-1])
    init_cond = ic.value(final_params)  # numeric initial state at the fitted parameters (Round 2 item 13)

    # Insert labels of the protein and phosphorylation sites
    param_names = get_param_names(num_psites, ODE_MODEL)
    if len(param_names) != final_params.size:
        logger.warning(
            "[%s] Parameter length (%d) != number of names (%d); truncating.",
            gene,
            final_params.size,
            len(param_names),
        )
    gene_psite_dict_local = {'Protein': gene}
    for name, value in zip(param_names, final_params):
        gene_psite_dict_local[name] = [value]

    # Solve ODE with final parameters
    sol_full, _ = solve_ode(final_params, init_cond, num_psites, time_points, **drive_kw)

    # Generate Labels
    labels = generate_labels(num_psites, ODE_MODEL)

    logger.info(f"[{gene}]      Generating plots...")

    # Generate phosphorylation ODE diagram
    illustrate(gene, num_psites, out_dir)

    # Create plotting instance
    plotter = Plotter(gene, out_dir)

    # Plot PCA
    pca_result, ev = plotter.plot_pca(sol_full, components=3)

    # Plot t-SNE
    tsne_result = plotter.plot_tsne(sol_full, perplexity=5)

    # Plot parallel coordinates
    plotter.plot_parallel(sol_full, labels)

    # Plot PCA components
    plotter.pca_components(sol_full, target_variance=0.99)

    # Plot ODE model fits
    plotter.plot_model_fit(seq_model_fit, Pr_data.flatten(), P_data, R_data.flatten(),
                           sol_full, num_psites, psite_values, time_points)

    # Simulate wild-type
    sol_wt, p_fit_wt = solve_ode(final_params, init_cond, num_psites, time_points, **drive_kw)

    # Generate combinations for knockouts
    knockout_combinations = generate_knockout_combinations(num_psites)
    knockout_results = {}

    # Loop through those combinations
    for knockout_setting in knockout_combinations:

        # Apply knockout settings
        final_params_ko = apply_knockout(final_params, knockout_setting, num_psites)

        # Solve ODE with knockout settings
        sol_ko, p_fit_ko = solve_ode(final_params_ko, init_cond, num_psites, time_points, **drive_kw)

        # Create a descriptive title for the plot and report
        knockout_name = []
        if knockout_setting['transcription']:
            knockout_name.append("Transcription KO")
        if knockout_setting['translation']:
            knockout_name.append("Translation KO")
        phospho = knockout_setting['phosphorylation']
        if phospho is True:
            knockout_name.append("Phospho KO")
        elif isinstance(phospho, list) and phospho:
            knockout_name.append(f"PhosphoSite KO {','.join(psite_values[p] for p in phospho)}")
        if not knockout_name:
            knockout_name = ["WT"]

        # Save the knockout result
        knockout_results["_".join(knockout_name)] = {
            "knockout_setting": knockout_setting,
            "sol_ko": sol_ko,
            "p_fit_ko": p_fit_ko,
        }

        # Update the file names based on KO
        plotter.gene = f"{gene}_knockouts_" + "_".join(knockout_name)

        # Create the dictionary to pass
        knockout_dict = {
            'WT': (time_points, sol_wt, p_fit_wt),
            'KO': (time_points, sol_ko, p_fit_ko),
        }

        # Plot the knockout results
        plotter.plot_knockouts(knockout_dict, num_psites, psite_values)

    # Save Parameters
    labelled_param_count = min(len(param_names), final_params.size)
    df_params = pd.DataFrame(
        np.asarray(estimated_params)[:, :labelled_param_count],
        columns=param_names[:labelled_param_count],
    )
    df_params.insert(0, "Time", time_points[:len(estimated_params)])
    df_params['Regularization'] = regularization_val
    param_path = os.path.join(out_dir, f"{gene}_parameters.xlsx")
    df_params.to_excel(param_path, index=False)

    perturbation_analysis = None
    trajectories_w_params = None

    if SENSITIVITY_ANALYSIS:
        # Perform Sensitivity Analysis
        # Perturbation of parameters around the estimated values
        perturbation_analysis, trajectories_w_params = sensitivity_analysis(Pr_data, P_data, R_data, final_params,
                                                                            time_points,
                                                                            num_psites, psite_values, labels, init_cond,
                                                                            gene, out_dir=out_dir, seed=seed,
                                                                            **drive_kw)

    # Return Results
    result = {
        "gene": gene,
        "labels": labels,
        "psite_labels": psite_values,
        "estimated_params": estimated_params,
        "model_fits": sol_full,
        # Phospho block = the last num_psites x len(time_points) values; the vector holds only the layers
        # with data, so a fixed offset (23 = 9 RNA + 14 protein) misreads genes without RNA or protein (P2).
        "seq_model_fit": _phospho_tail(seq_model_fit, num_psites, len(time_points)),
        "observed_data": P_data,
        "errors": errors,
        "final_params": final_params,
        "param_df": df_params,
        "gene_psite_data": gene_psite_dict_local,
        "mse": mse,
        "initial_conditions": ic.record(),
        "optimizer": opt_info,
        "masked_targets": masked_targets,
        "mae": mae,
        "pca_result": pca_result,
        "ev": ev,
        "tsne_result": tsne_result,
        "perturbation_analysis": perturbation_analysis if SENSITIVITY_ANALYSIS else None,
        "perturbation_curves_params": trajectories_w_params if SENSITIVITY_ANALYSIS else None,
        "knockout_results": knockout_results,
        "regularization": regularization_val
    }
    if drive_inputs is not None:  # kinase drive fallback counts for metadata.json (P10); absent under "constant"
        result["kinase_drive"] = drive_report
    return result


def _phospho_tail(seq_model_fit, num_psites, n_t):
    """Phospho block of the flat fit vector [RNA? | protein? | phospho] as (num_psites, n_t) (P2)."""
    flat = np.asarray(seq_model_fit).reshape(-1)
    n = int(num_psites) * int(n_t)
    if flat.size < n:
        raise ValueError(f"fit vector has {flat.size} values; need {n} phospho values.")
    return flat[flat.size - n:].reshape(int(num_psites), int(n_t))


def process_gene_wrapper(gene, protein_data, kinase_data, mrna_data, time_points, bounds, out_dir=OUT_DIR,
                         seed=SENSITIVITY_SEED, drive_inputs=None):
    """
    Wrapper function to process a gene.

    Args:
        gene (str): Gene name.
        protein_data (pd.DataFrame): DataFrame containing protein-only data.
        kinase_data (pd.DataFrame): DataFrame containing kinase data.
        mrna_data (pd.DataFrame): DataFrame containing mRNA data.
        time_points (list): List of time points for the experiment.
        bounds (tuple): Bounds for parameter estimation.
        out_dir (str, optional): Output directory for saving results. Defaults to OUT_DIR.
        drive_inputs (optional): ProtwiseDriveInputs for [ode] kinase_drive = "kinopt"; None = legacy model.

    Returns:
        dict: A dictionary containing the results of the gene processing.
    """
    drive_kw = {} if drive_inputs is None else {"drive_inputs": drive_inputs}
    return process_gene(
        gene=gene,
        protein_data=protein_data,
        kinase_data=kinase_data,
        mrna_data=mrna_data,
        time_points=time_points,
        bounds=bounds,
        out_dir=out_dir,
        seed=seed,
        **drive_kw,
    )
