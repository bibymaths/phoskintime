from protwise.paramest.normest import normest


def estimate_parameters(gene, pr_data, p_data, r_data, init_cond, num_psites, time_points, bounds, drive=None):
    """
    Wrapper around the normal estimation workflow in ``paramest/normest.py``.

    This function delegates parameter estimation to :func:`paramest.normest.normest`.
    There is currently only one estimation mode (normal). A sequential estimation mode
    does not exist; ``paramest/seqest.py`` is not part of this package.

    Args:
        gene (str): Gene name.
        pr_data (array): Array of protein data.
        p_data (array): Array of protein-phospho data.
        r_data (array): Array of RNA data.
        init_cond (array): Initial conditions for the model.
        num_psites (int): Number of phosphorylation sites.
        time_points (array): Time points for the data.
        bounds (tuple): Bounds for the parameter estimation.
        drive: Optional kinase drive (protwise.models.kinase_drive.SiteDrive, [ode] kinase_drive = "kinopt");
            None (default) fits the legacy constant-input model.

    Returns:
        model_fits (list): List of model fits.
        estimated_params (array): Estimated parameters.
        seq_model_fit (array): Model fit array of shape (num_psites, len(time_points)).
        errors (array): Errors in the estimation.
        reg_term (float): Regularization term.
        opt_info (dict): Optimizer status, iterations, best iteration, objectives and gradient norm.
    """

    # For normal estimation, we use the provided bounds and fixed parameters
    estimated_params, model_fits, errors, reg_term, opt_info = normest(
        gene, pr_data, p_data, r_data, init_cond, num_psites, time_points, bounds, drive=drive
    )

    # For normal estimation, model_fits[0][1] is already an array of shape (num_psites, len(time_points))
    seq_model_fit = model_fits[0][1]

    return model_fits, estimated_params, seq_model_fit, errors, reg_term, opt_info
