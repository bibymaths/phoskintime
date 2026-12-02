"""Rebuild networkmodel posterior objective from saved run artifacts.

This module exists so posterior chains can be launched as independent Python
processes without pickling a live JAX/Diffrax objective.

Main entry points: ``build_run_system`` (the one path from the inputs and a run's settings to the network and
``System``), ``load_run_system`` (the fitted System of a finished run), ``write_posterior_payload`` (the files a worker
needs) and ``build_networkmodel_posterior_context`` (the ``InferenceContext`` a posterior or profile worker rebuilds
from that payload).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from networkmodel.config import RESULTS_DIR

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)

import numpy as np
import pandas as pd

from networkmodel.BuildMatrix import build_W_parallel, build_tf_matrix
from networkmodel.OptimizationProblem import GlobalODEScalarObjective, build_weight_functions
from networkmodel.BayesianInference import InferenceContext
from networkmodel.backend import detect_data_mode
from networkmodel.cache import prepare_fast_loss_data
from networkmodel.config import (
    TIME_POINTS_PROTEIN,
    WEIGHTING_METHOD_PROTEIN,
    WEIGHTING_METHOD_RNA,
)
from networkmodel.io import load_data
from networkmodel.network import KinaseInput, System
from networkmodel.params import init_raw_params
from networkmodel.utils import normalize_fc_to_t0, calculate_bio_bounds, n_eff_from_loss_data

from config.logconf import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)


def _build_parameter_names(theta0, slices, idx) -> list[str]:
    """Parameter names in θ order: ``c_k[kinase]``, ``Dp_i[protein_site]``, the scalars by name, the other groups
    as ``<group>[protein]``."""
    parameter_names = np.empty(theta0.shape[0], dtype=object)

    for name, sl in slices.items():
        if name == "c_k":
            labels = [f"c_k[{k}]" for k in idx.kinases]
        elif name == "Dp_i":
            labels = [
                f"Dp_i[{p}_{s}]"
                for p, sites in zip(idx.proteins, idx.sites)
                for s in sites
            ]
        elif name in ("tf_scale", "lambda_kin", "lambda_tf"):
            labels = [name]
        else:
            labels = [f"{name}[{p}]" for p in idx.proteins]

        parameter_names[sl] = labels

    return parameter_names.tolist()


def live_settings(args) -> dict:
    """The settings ``build_run_system`` reads, from a live run's arguments (the runner): the same keys a finished run
    records in metadata.json effective_settings (networkmodel.run_settings).

    Args:
        args (argparse.Namespace): The runner's parsed arguments.

    Returns:
        dict: scaling_method, time_points (protein, rna, phospho), parameterisation, model_code,
        initial_condition_policy, steady_state_tol and options.
    """
    from networkmodel import options as _options
    from networkmodel.config import MODEL, SCALING_METHOD

    return {"scaling_method": getattr(args, "scaling_method", None) or SCALING_METHOD,
            "time_points": {"protein": [float(x) for x in args.time_points_protein],
                            "rna": [float(x) for x in args.time_points_rna],
                            "phospho": [float(x) for x in args.time_points_phospho]},
            "parameterisation": str(getattr(args, "parameterisation", "softplus")),
            "model_code": int(getattr(args, "model_code", MODEL)),
            "initial_condition_policy": str(getattr(args, "initial_condition_policy", "data")),
            "steady_state_tol": float(getattr(args, "steady_state_tol", 1e-8)),
            "options": _options.effective(args)}


def kinase_network_for_rebuild(df_kin, cfg: dict):
    """The kinase network a rebuild uses: the pruned network the fit saved (``cfg["preprocessed_kinase_net"]``, when the
    fit ran network preprocessing), else ``df_kin``.

    Args:
        df_kin (pd.DataFrame): The kinase network from the inputs.
        cfg (dict): The run configuration.

    Returns:
        pd.DataFrame: The kinase network to use.

    Raises:
        FileNotFoundError: If the saved pruned network is named but missing.
    """
    pruned = (cfg or {}).get("preprocessed_kinase_net")
    if not pruned:
        return df_kin
    path = Path(pruned)
    if not path.is_file():
        raise FileNotFoundError(f"preprocessed kinase network not found: {path}")
    return pd.read_csv(path)


def build_run_system(args, cfg: dict, run_eff: dict, *, preprocess=None, log=None):
    """The run's network and System, built from its inputs and settings: the ONE path from the inputs to the model,
    used by the fit (runner), the posterior/profile/multistart-worker rebuild and the analysis scripts (DECISIONS_S6
    3c), so all of them use the same network.

    Steps: data loading and scaling (networkmodel.io.load_data, with the run's options), normalize_fc_steady, the
    mechanistic site filter (phospho rows of (protein, site) pairs without a kinase edge), optional network
    preprocessing (``preprocess``: the runner's hyperedge pruning; a rebuild passes the pruned network the fit saved,
    ``cfg["preprocessed_kinase_net"]``), the regulators (tf_orphan_policy, weight smoothing; N31, N32), the
    observation filters, W and the TF matrix, the kinase/TF drives, the defaults (c_k start per ck_prior_centre) and
    the initial conditions.

    ``args``: inputs (kinase_net, tf_net, ms, rna, kinopt, tfopt), cores, normalize_fc_steady,
    use_initial_condition_from_data; ``run_eff``: load_run_settings(run) for a rebuild, live_settings(args) for the
    fit. Returns a SimpleNamespace (idx, df_kin, df_tf_model, tf_info, df_prot, df_rna, df_pho, df_prot_raw, kin_in,
    W_global, tf_mat, tf_deg, defaults, sys, kin_beta_map, tf_beta_map, options, report).

    The run's options are set on ``args`` (they drive ``load_data``), as are its scaling method and time grids.

    Args:
        args (argparse.Namespace | SimpleNamespace): Inputs and switches as above; modified in place.
        cfg (dict): The run configuration (``preprocessed_kinase_net`` for a rebuild).
        run_eff (dict): The run's settings.
        preprocess (Callable | None): The runner's network preprocessing, or None.
        log (logging.Logger | None): Logger; None uses this module's logger.

    Returns:
        SimpleNamespace: The fields listed above, plus weight_cfg.

    Raises:
        ValueError: If the run's model code differs from the loaded configuration's model.
    """
    from networkmodel import options as _options
    from networkmodel import parameterisation as _param_mode

    log = log or logger
    _param_mode.set_mode(str(run_eff.get("parameterisation", "softplus")))  # T1.1: the run's own coordinate
    from networkmodel.config import MODEL as _current_model

    if run_eff.get("model_code") is not None and int(run_eff["model_code"]) != int(_current_model):
        raise ValueError(
            f"The run used model {run_eff['model_code']} but the loaded configuration selects model {_current_model}; "
            "rebuild with the run's configuration (--conf / PHOSKINTIME_NETWORKMODEL_CONFIG) (N7, 6a)."
        )
    opts = _options.from_run(run_eff)
    for key, value in opts.items():  # the run's options drive load_data (missing_alpha_policy, signs, KinOpt α)
        setattr(args, key, value)
    args.scaling_method = run_eff["scaling_method"]
    args.time_points_protein = np.asarray(run_eff["time_points"]["protein"], dtype=float)
    args.time_points_rna = np.asarray(run_eff["time_points"]["rna"], dtype=float)
    args.time_points_phospho = np.asarray(run_eff["time_points"]["phospho"], dtype=float)
    report = {}

    df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map = load_data(args)

    if args.normalize_fc_steady:
        df_prot = normalize_fc_to_t0(df_prot)
        df_pho = normalize_fc_to_t0(df_pho)
        log.info("[Data] Normalized protein and phospho FC to t=0.")

    df_prot_raw = df_prot.copy()

    for _df in (df_kin, df_pho):
        _df["protein"] = _df["protein"].astype(str).str.strip()
    df_kin["psite"] = df_kin["psite"].astype(str).str.strip()
    df_pho["psite"] = df_pho["psite"].astype(str).str.strip()

    # Mechanistic site filter: phospho rows only for (protein, site) pairs with a kinase edge.
    kin_site_pairs = set(zip(df_kin["protein"].values, df_kin["psite"].values))
    df_pho_unfiltered = df_pho.copy()  # orphan TFs' own sites, for tf_data_drive_measurement = "phospho" (N31)
    n_before = len(df_pho)
    pairs = list(zip(df_pho["protein"].values, df_pho["psite"].values))
    keep = np.fromiter(((p, s) in kin_site_pairs for (p, s) in pairs), dtype=bool, count=len(pairs))
    df_pho = df_pho.loc[keep].copy()
    report["phospho_site_filter"] = {"rows_before": int(n_before), "rows_after": int(len(df_pho))}
    log.info(f"[Phospho] Mechanistic site filter: {n_before} → {len(df_pho)} (dropped {n_before - len(df_pho)})")

    if preprocess is not None:
        df_kin = preprocess(df_kin, df_tf, df_prot, df_pho, df_rna)
    else:
        df_kin = kinase_network_for_rebuild(df_kin, cfg)

    # N31, N32: the run's own regulator settings.
    from networkmodel.tf_orphans import attach_tf_drive, drop_driven_observations, prepare_regulators

    df_kin, df_tf_model, idx, tf_info = prepare_regulators(
        df_kin, df_tf, df_prot, df_pho, df_rna, drive_pho=df_pho_unfiltered, kin_beta_map=kin_beta_map,
        tf_beta_map=tf_beta_map, policy=str(opts["tf_orphan_policy"]),
        measurement=str(opts["tf_data_drive_measurement"]), fallback=str(opts["data_drive_fallback"]),
        lambda_kin=float(opts["weight_smoothing_kin"]), lambda_tf=float(opts["weight_smoothing_tf"]),
        signed=str(opts["weight_smoothing_signed"]), estimate=bool(opts["weight_smoothing_estimate"]), log=log)
    df_prot, df_rna, df_pho = drop_driven_observations(tf_info, df_prot, df_rna, df_pho, log=log)

    n_counts = (len(df_prot), len(df_rna), len(df_pho))
    df_prot = df_prot[df_prot["protein"].isin(idx.proteins)].copy()
    df_rna = df_rna[df_rna["protein"].isin(idx.proteins)].copy()
    df_pho = df_pho[df_pho["protein"].isin(idx.proteins)].copy()
    site_ok = np.fromiter((s in set(idx.sites[idx.p2i[p]]) for p, s in zip(df_pho["protein"], df_pho["psite"])),
                          dtype=bool, count=len(df_pho))
    report["observations_in_model"] = {
        "protein": [int(n_counts[0]), int(len(df_prot))], "rna": [int(n_counts[1]), int(len(df_rna))],
        "phospho": [int(n_counts[2]), int(len(df_pho))],
        "phospho_rows_of_sites_not_in_the_model": int((~site_ok).sum()),  # ignored by the loss (N18)
        "note": "[before, after] the restriction to the model's proteins"}
    log.info(f"[Data] Observation filtering by model index | Protein: {n_counts[0]} → {len(df_prot)}, "
             f"RNA: {n_counts[1]} → {len(df_rna)}, Phospho: {n_counts[2]} → {len(df_pho)}")

    df_prot_kin = df_prot_raw[df_prot_raw["protein"].isin(idx.kinases)].copy()
    kin_in = KinaseInput(idx.kinases, df_prot_kin, grid=args.time_points_protein)

    weight_cfg = build_weight_functions(
        method_protein=getattr(args, "weighting_method_protein", WEIGHTING_METHOD_PROTEIN),
        method_rna=getattr(args, "weighting_method_rna", WEIGHTING_METHOD_RNA),
        time_grid=args.time_points_protein,
    )
    df_prot["w"] = 1.0  # the scalar objective uses global lambdas: uniform per-row weights
    df_rna["w"] = 1.0

    W_global = build_W_parallel(df_kin, idx, n_cores=int(args.cores))
    tf_mat = build_tf_matrix(df_tf_model, idx, tf_beta_map=tf_beta_map)
    tf_deg = np.asarray(np.abs(tf_mat).sum(axis=1)).ravel().astype(np.float64)
    tf_deg[tf_deg < 1e-12] = 1.0

    defaults = {
        "c_k": np.array([max(0.01, float(kin_beta_map.get(k, 1.0))) for k in idx.kinases]),
        "A_i": np.ones(idx.N),
        "B_i": np.full(idx.N, 0.05),
        "C_i": np.full(idx.N, 0.5),
        "D_i": np.full(idx.N, 0.05),
        "Dp_i": np.full(idx.total_sites, 0.1),
        "E_i": np.ones(idx.N),
        "tf_scale": 1.0,
    }
    if opts["ck_prior_centre"] == "design" and len(idx.kinases):
        # c_k starts at the geometric middle of its design box (N38: KinOpt's β is a share, not a scale).
        bounds = calculate_bio_bounds(idx, df_prot, df_rna, tf_mat, kin_in, time_points={
            "protein": args.time_points_protein, "rna": args.time_points_rna, "phospho": args.time_points_phospho})
        lo, hi = bounds["c_k"]
        defaults["c_k"] = np.full(len(idx.kinases), float(np.sqrt(lo * hi)))
    if opts["weight_smoothing_estimate"]:
        defaults["lambda_kin"] = max(float(opts["weight_smoothing_kin"]), LAMBDA_START_MIN)
        defaults["lambda_tf"] = max(float(opts["weight_smoothing_tf"]), LAMBDA_START_MIN)

    sys_obj = System(idx, W_global, tf_mat, kin_in, defaults, tf_deg)
    attach_tf_drive(sys_obj, idx, tf_info)
    if opts["weight_smoothing_estimate"]:  # LK-1: W(λ), TF(λ) blended in the RHS
        tg = tf_info["smoothing"]["targets"]
        sys_obj.smoothing_targets = {
            "W0": W_global.copy(), "TF0": tf_mat.copy(),
            "W1": build_W_parallel(df_kin.assign(alpha=tg["kin_alpha"]), idx, n_cores=int(args.cores)),
            "TF1": build_tf_matrix(df_tf_model.assign(alpha=tg["tf_alpha"]), idx, tf_beta_map=tf_beta_map)
            if df_tf_model is not None and len(df_tf_model) else tf_mat * 0.0}

    # T1.2: the run's own initial-condition policy (missing = "data").
    sys_obj.ic_policy = str(run_eff.get("initial_condition_policy", "data"))
    sys_obj.steady_state_tol = float(run_eff.get("steady_state_tol", 1e-8))
    sys_obj.observable_reference = str(opts["observable_reference"])
    _options.check_combinations(opts, scaling_method=run_eff["scaling_method"],
                                initial_condition_policy=sys_obj.ic_policy)
    from networkmodel.baselines import baseline_times_for

    sys_obj.baseline_times = baseline_times_for(sys_obj.observable_reference, run_eff["time_points"],
                                                run_eff.get("baseline_times"))
    # LK-1: the data term (backend.make_simple_objective reads these from the System).
    sys_obj.observation_model = str(opts["observation_model"])
    sys_obj.noise_sigma = str(opts["noise_sigma"])
    sys_obj.noise_delta = _options.noise_delta(opts)

    if args.use_initial_condition_from_data:
        sys_obj.attach_initial_condition_data(df_prot=df_prot, df_rna=df_rna, df_pho=df_pho)
        sys_obj.set_initial_conditions()

    return SimpleNamespace(idx=idx, df_kin=df_kin, df_tf_model=df_tf_model, tf_info=tf_info, df_prot=df_prot,
                           df_rna=df_rna, df_pho=df_pho, df_prot_raw=df_prot_raw, kin_in=kin_in, W_global=W_global,
                           tf_mat=tf_mat, tf_deg=tf_deg, defaults=defaults, sys=sys_obj, kin_beta_map=kin_beta_map,
                           tf_beta_map=tf_beta_map, options=opts, report=report, weight_cfg=weight_cfg)


LAMBDA_START_MIN = 1e-3  # weight_smoothing_estimate: λ starts at max(configured λ, 1e-3) (positive coordinate)


def load_run_system(run_dir, *, params_file: str = "fitted_params_picked.json", cores: int = 1):
    """The fitted System of a finished run (its network per build_run_system, its fitted parameters), from the run's
    metadata.json (command_arguments) and recorded settings. Input paths are the run's; relative ones resolve against
    the working directory, as in the run (KNOWN_ISSUES N37).

    The pruned network ``networkpruning/pruned_network_for_workers.csv`` is used when the run enabled network
    preprocessing and the file exists.

    Args:
        run_dir (str | Path): The finished run's output folder.
        params_file (str): JSON file of fitted parameters in ``run_dir``; keys that are defaults of the system are
            applied.
        cores (int): Cores for the rebuild.

    Returns:
        SimpleNamespace: The ``build_run_system`` result with the fitted parameters applied to ``sys`` and
        ``run_settings`` set.
    """
    import json as _json

    from networkmodel.run_settings import load_run_settings

    run_dir = Path(run_dir)
    meta = _json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    ca = meta["command_arguments"]
    run_eff = load_run_settings(run_dir)
    args = SimpleNamespace(**{k: ca.get(k) for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt",
                                                     "collectri")},
                           output_dir=str(run_dir), cores=int(cores),
                           normalize_fc_steady=bool(ca.get("normalize_fc_steady", False)),
                           use_initial_condition_from_data=bool(ca.get("use_initial_condition_from_data", False)))
    cfg = {}
    pruned = run_dir / "networkpruning" / "pruned_network_for_workers.csv"
    if ca.get("enable_network_preprocessing") and pruned.is_file():
        cfg["preprocessed_kinase_net"] = str(pruned)
    net = build_run_system(args, cfg, run_eff)
    fitted = _json.loads((run_dir / params_file).read_text(encoding="utf-8"))
    scalars = ("tf_scale", "lambda_kin", "lambda_tf")
    net.sys.update(**{k: (np.asarray(v, dtype=np.float64) if k not in scalars else float(np.ravel(v)[0]))
                      for k, v in fitted.items() if k in net.defaults})
    net.run_settings = run_eff
    return net


def build_networkmodel_posterior_context(run_config_path: str | Path, chain_output_dir: str | Path,
                                        *, prior_off: bool = False) -> InferenceContext:
    """Rebuild an InferenceContext from saved posterior run config.

    This function intentionally reconstructs the objective in a fresh process. ``prior_off=True`` rebuilds the
    data-only objective (prior weight 0), used by the profile likelihood (DECISIONS_C1 item 1).

    The system comes from ``build_run_system`` with the run's recorded settings (N7, never the current config). θ0
    and the bounds are the saved payload arrays; the rebuilt layout (including the prior's fitted hyperparameters,
    PRIOR-B) and the parameter names must match them. With the prior on, the run's ``priors_resolved.csv`` is used
    (PRIOR-A).

    Args:
        run_config_path (str | Path): The payload's ``posterior_run_config.json``.
        chain_output_dir (str | Path): The worker's output folder (the context's ``output_dir``).
        prior_off (bool): Rebuild the data-only objective.

    Returns:
        InferenceContext: The objective, θ0, bounds, data mode, parameter names, optimizer settings and n_eff.

    Raises:
        ValueError: If the rebuilt θ layout, the parameter names or the resolved priors do not match the payload.
        FileNotFoundError: If the prior is on and the run has no ``priors_resolved.csv``.
    """
    run_config_path = Path(run_config_path)
    with open(run_config_path) as f:
        cfg = json.load(f)

    base_output_dir, payload_dir = run_directories(run_config_path, cfg)

    theta0 = np.load(payload_dir / "posterior_theta0.npy")
    lower = np.load(payload_dir / "posterior_lower.npy")
    upper = np.load(payload_dir / "posterior_upper.npy")

    with open(payload_dir / "posterior_parameter_names.json") as f:
        saved_parameter_names = json.load(f)

    args = SimpleNamespace(
        kinase_net=cfg["kinase_net"],
        tf_net=cfg["tf_net"],
        ms=cfg["ms"],
        rna=cfg["rna"],
        kinopt=cfg["kinopt"],
        collectri=cfg.get("collectri", ""),
        tfopt=cfg["tfopt"],
        output_dir=str(base_output_dir),
        cores=int(cfg.get("rebuild_cores", 1)),
        max_iter=int(cfg.get("max_iter", cfg.get("n_gen", 50))),  # n_gen: former name
        seed=int(cfg.get("seed", 0)),
        lambda_prior=float(cfg["lambdas"]["prior"]),
        lambda_protein=float(cfg["lambdas"]["protein"]),
        lambda_rna=float(cfg["lambdas"]["rna"]),
        lambda_phospho=float(cfg["lambdas"]["phospho"]),
        normalize_fc_steady=bool(cfg.get("normalize_fc_steady", False)),
        use_initial_condition_from_data=bool(cfg.get("use_initial_condition_from_data", False)),
        scan=False,
        sensitivity=False,
        solver="jaxopt",
    )

    # N7 (6a): the run's own recorded settings, never the current config.toml.
    from networkmodel.run_settings import load_run_settings, solver_config_from

    run_eff = load_run_settings(base_output_dir)
    net = build_run_system(args, cfg, run_eff)
    idx, df_prot, df_rna, df_pho = net.idx, net.df_prot, net.df_rna, net.df_pho
    tf_mat, kin_in, defaults, sys_obj = net.tf_mat, net.kin_in, net.defaults, net.sys
    # T1.3: the run's own observable scaling (missing = "fold_change").
    _scaling = str(run_eff.get("observable_scaling", "fold_change"))

    solver_times = np.unique(
        np.concatenate([args.time_points_protein, args.time_points_rna, args.time_points_phospho])
    )

    loss_data = prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, solver_times)
    if _scaling != "fold_change":
        loss_data["observable_scaling"] = _scaling
    from networkmodel.baselines import baseline_index  # baseline times defined once (N7)

    loss_data["prot_base_idx"] = baseline_index(solver_times, "protein", sys_obj.baseline_times)
    loss_data["rna_base_idx"] = baseline_index(solver_times, "rna", sys_obj.baseline_times)
    loss_data["pho_base_idx"] = baseline_index(solver_times, "phospho", sys_obj.baseline_times)

    custom_bounds = calculate_bio_bounds(
        idx, df_prot, df_rna, tf_mat, kin_in,
        time_points={"protein": args.time_points_protein, "rna": args.time_points_rna,
                     "phospho": args.time_points_phospho})
    theta0_build, slices, xl_build, xu_build = init_raw_params(defaults, custom_bounds=custom_bounds)
    # PRIOR-B: a run with fitted prior hyperparameters (c_k partial pooling) has them on the tail of θ; the layout
    # comes from the run's own priors_resolved.csv.
    from networkmodel.priors import Prior

    _pr_csv = base_output_dir / "priors_resolved.csv"
    run_prior = Prior.from_csv(_pr_csv) if _pr_csv.is_file() else None
    _n_hyper = run_prior.n_hyper if run_prior is not None else 0
    if _n_hyper:
        theta0_build = np.concatenate([theta0_build, np.zeros(_n_hyper)])

    if theta0_build.shape != theta0.shape:
        raise ValueError(
            f"Rebuilt theta layout does not match saved theta0: "
            f"rebuilt={theta0_build.shape}, saved={theta0.shape}"
        )

    rebuilt_parameter_names = list(_build_parameter_names(theta0_build[:len(theta0_build) - _n_hyper], slices, idx))
    if _n_hyper:
        rebuilt_parameter_names += [h["parameter"] for h in run_prior.hyper_rows]
    if len(saved_parameter_names) != len(rebuilt_parameter_names):
        raise ValueError(
            "Saved parameter_names length does not match rebuilt parameter layout: "
            f"{len(saved_parameter_names)} vs {len(rebuilt_parameter_names)}"
        )

    lambdas = {
        "protein": float(cfg["lambdas"]["protein"]),
        "rna": float(cfg["lambdas"]["rna"]),
        "phospho": float(cfg["lambdas"]["phospho"]),
        "prior": 0.0 if prior_off else float(cfg["lambdas"]["prior"]),
    }

    mode = detect_data_mode(loss_data=loss_data, logger_obj=logger)

    # PRIOR-A: the run's own priors_resolved.csv; prior_off (data-only profiles) uses no prior.
    prior = run_prior.without_term() if (prior_off and _n_hyper) else None
    if not prior_off:
        if run_prior is None:
            raise FileNotFoundError(f"{_pr_csv} not found: a rebuild with the prior needs the run's own resolved "
                                    "priors (PRIOR-A); this run predates them.")
        prior = run_prior
        _names = [r["parameter"] for r in prior.rows] + [h["parameter"] for h in prior.hyper_rows]
        if _names != list(rebuilt_parameter_names):
            raise ValueError("priors_resolved.csv parameters do not match the rebuilt parameter layout.")

    problem = GlobalODEScalarObjective(
        prior=prior,
        sys=sys_obj,
        slices=slices,
        loss_data=loss_data,
        defaults=defaults,
        lambdas=lambdas,
        time_grid=solver_times,
        xl=lower,
        xu=upper,
        data_mode=mode,
        solver_config=solver_config_from(run_eff),
    )

    ctx = InferenceContext(
        objective_fun=problem.objective,
        theta0=theta0,
        lower=lower,
        upper=upper,
        mode=mode,
        output_dir=chain_output_dir,
        parameter_names=saved_parameter_names,
        maxiter=int(cfg.get("max_iter", cfg.get("n_gen", 50))),
        tol=float(cfg.get("tol", 1e-6)),
        optimizer=str(cfg.get("optimizer", "projected_gradient")),
        n_eff=n_eff_from_loss_data(loss_data, mode, weights=lambdas),
    )

    return ctx


def run_directories(run_config_path: str | Path, cfg: dict) -> tuple[Path, Path]:
    """The run's output folder and payload folder, taken from where the payload file is (V27).

    The payload stores absolute ``output_dir`` and ``payload_dir``; they are wrong after the run folder is copied or
    moved, and a worker would then read and write the original folder. A payload in ``<run>/posterior_payload/`` therefore
    defines both folders by its own location; a payload anywhere else keeps its stored folders.

    Args:
        run_config_path (str | Path): The payload's ``posterior_run_config.json``.
        cfg (dict): Its parsed content.

    Returns:
        tuple[Path, Path]: ``(output_dir, payload_dir)``.
    """
    payload_dir = Path(run_config_path).resolve().parent
    if payload_dir.name == "posterior_payload":
        return payload_dir.parent, payload_dir
    return Path(cfg["output_dir"]), Path(cfg["payload_dir"])


def write_posterior_payload(
        *,
        ctx: InferenceContext,
        runner_args,
        lambdas: dict,
        output_dir: str | Path,
) -> Path:
    """Write posterior payload needed by standalone posterior worker.

    Writes ``<output_dir>/posterior_payload/``: posterior_theta0.npy, posterior_lower.npy, posterior_upper.npy,
    posterior_parameter_names.json and posterior_run_config.json (input paths, cores, max_iter, seed, switches,
    lambdas, tol, optimizer and, when set, the pruned kinase network).

    Args:
        ctx (InferenceContext): The fit's context (θ0, bounds, parameter names, tol, optimizer).
        runner_args (argparse.Namespace): The runner's arguments.
        lambdas (dict): The weights "protein", "rna", "phospho" and "prior".
        output_dir (str | Path): The run's output folder.

    Returns:
        Path: The path of posterior_run_config.json.
    """
    output_dir = Path(output_dir)
    payload_dir = output_dir / "posterior_payload"
    payload_dir.mkdir(parents=True, exist_ok=True)

    np.save(payload_dir / "posterior_theta0.npy", np.asarray(ctx.theta0, dtype=np.float64))
    np.save(payload_dir / "posterior_lower.npy", np.asarray(ctx.lower, dtype=np.float64))
    np.save(payload_dir / "posterior_upper.npy", np.asarray(ctx.upper, dtype=np.float64))

    with open(payload_dir / "posterior_parameter_names.json", "w") as f:
        json.dump(list(ctx.parameter_names or []), f, indent=2)

    run_config = {
        "output_dir": str(output_dir),
        "payload_dir": str(payload_dir),
        "kinase_net": str(runner_args.kinase_net),
        "tf_net": str(runner_args.tf_net),
        "ms": str(runner_args.ms),
        "rna": str(runner_args.rna),
        "collectri": str(getattr(runner_args, "collectri", "") or ""),
        "kinopt": str(runner_args.kinopt),
        "tfopt": str(runner_args.tfopt),
        "cores": int(getattr(runner_args, "cores", 1)),
        "rebuild_cores": 1,
        "max_iter": int(getattr(runner_args, "max_iter", 50)),
        "seed": int(getattr(runner_args, "seed", 0)),
        "normalize_fc_steady": bool(getattr(runner_args, "normalize_fc_steady", False)),
        "use_initial_condition_from_data": bool(getattr(runner_args, "use_initial_condition_from_data", False)),
        "lambdas": {
            "protein": float(lambdas["protein"]),
            "rna": float(lambdas["rna"]),
            "phospho": float(lambdas["phospho"]),
            "prior": float(lambdas["prior"]),
        },
        "tol": float(getattr(ctx, "tol", 1e-6)),
        "optimizer": str(getattr(ctx, "optimizer", "projected_gradient")),
    }

    preprocessed_kinase_net = getattr(runner_args, "preprocessed_kinase_net", "")
    if preprocessed_kinase_net:
        run_config["preprocessed_kinase_net"] = str(preprocessed_kinase_net)

    run_config_path = payload_dir / "posterior_run_config.json"
    with open(run_config_path, "w") as f:
        json.dump(run_config, f, indent=2)

    return run_config_path
