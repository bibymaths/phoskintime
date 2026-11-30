"""Rebuild networkmodel posterior objective from saved run artifacts.

This module exists so posterior chains can be launched as independent Python
processes without pickling a live JAX/Diffrax objective.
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

from config.config import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)


def _build_parameter_names(theta0, slices, idx) -> list[str]:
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
        elif name == "tf_scale":
            labels = ["tf_scale"]
        else:
            labels = [f"{name}[{p}]" for p in idx.proteins]

        parameter_names[sl] = labels

    return parameter_names.tolist()


def _prepare_tf_model(df_tf, df_kin, df_prot, df_rna, df_pho, kin_beta_map, tf_beta_map, **policy):
    """(TF edges, Index) of the default policy; kept for scripts. The shared implementation is
    networkmodel.tf_orphans.prepare_regulators (N31)."""
    from networkmodel.tf_orphans import prepare_regulators

    _, df_tf_model, idx, _ = prepare_regulators(df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map=kin_beta_map,
                                                tf_beta_map=tf_beta_map, log=logger, **policy)
    return df_tf_model, idx


def _load_data_for_posterior_context(args, cfg: dict):
    """Load worker data, replacing df_kin with persisted preprocessed network when present."""
    df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map = load_data(args)
    preprocessed_path = cfg.get("preprocessed_kinase_net")
    if preprocessed_path:
        path = Path(preprocessed_path)
        if not path.is_file():
            raise FileNotFoundError(f"preprocessed kinase network not found: {path}")
        df_kin = pd.read_csv(path)
    return df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map


def build_run_system(args, cfg: dict, run_eff: dict):
    """The run's network and System as its fit built them, from the run's own inputs and recorded settings: data
    loading and scaling, the mechanistic site filter, the regulators (tf_orphan_policy, weight smoothing; N31, N32),
    the observation filters, W and the TF matrix, the kinase/TF drives and the initial conditions. Shared by the
    posterior/profile rebuild and the analysis scripts (DECISIONS_S6 3c), so they use the fitted network.

    ``args``: inputs (kinase_net, tf_net, ms, rna, phospho, kinopt, tfopt), cores, normalize_fc_steady,
    use_initial_condition_from_data; ``cfg``: optional preprocessed_kinase_net; ``run_eff``: load_run_settings(run).
    Returns a SimpleNamespace (idx, df_kin, df_tf_model, tf_info, df_prot, df_rna, df_pho, kin_in, W_global, tf_mat,
    tf_deg, defaults, sys, kin_beta_map, tf_beta_map)."""
    from networkmodel import parameterisation as _param_mode

    _param_mode.set_mode(str(run_eff.get("parameterisation", "softplus")))  # T1.1: the run's own coordinate
    from networkmodel.config import MODEL as _current_model

    if run_eff.get("model_code") is not None and int(run_eff["model_code"]) != int(_current_model):
        raise ValueError(
            f"The run used model {run_eff['model_code']} but the loaded configuration selects model {_current_model}; "
            "rebuild with the run's configuration (--conf / PHOSKINTIME_NETWORKMODEL_CONFIG) (N7, 6a)."
        )
    args.scaling_method = run_eff["scaling_method"]
    args.time_points_protein = np.asarray(run_eff["time_points"]["protein"], dtype=float)
    args.time_points_rna = np.asarray(run_eff["time_points"]["rna"], dtype=float)
    args.time_points_phospho = np.asarray(run_eff["time_points"]["phospho"], dtype=float)

    df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map = _load_data_for_posterior_context(args, cfg)

    if args.normalize_fc_steady:
        df_prot = normalize_fc_to_t0(df_prot)
        df_pho = normalize_fc_to_t0(df_pho)

    df_prot_raw = df_prot.copy()

    for _df in (df_kin, df_pho):
        _df["protein"] = _df["protein"].astype(str).str.strip()

    df_kin["psite"] = df_kin["psite"].astype(str).str.strip()
    df_pho["psite"] = df_pho["psite"].astype(str).str.strip()

    kin_site_pairs = set(zip(df_kin["protein"].values, df_kin["psite"].values))
    df_pho_unfiltered = df_pho.copy()  # orphan TFs' own sites (N31), as in the runner
    pairs = list(zip(df_pho["protein"].values, df_pho["psite"].values))
    keep = np.fromiter(((p, s) in kin_site_pairs for (p, s) in pairs), dtype=bool, count=len(pairs))
    df_pho = df_pho.loc[keep].copy()

    # N31, N32: the run's own regulator settings (missing = the former behaviour).
    from networkmodel.tf_orphans import attach_tf_drive, drop_driven_observations, prepare_regulators

    df_kin, df_tf_model, idx, tf_info = prepare_regulators(
        df_kin, df_tf, df_prot, df_pho, df_rna, drive_pho=df_pho_unfiltered, kin_beta_map=kin_beta_map,
        tf_beta_map=tf_beta_map, policy=str(run_eff.get("tf_orphan_policy", "proxy")),
        measurement=str(run_eff.get("tf_data_drive_measurement", "mrna")),
        fallback=str(run_eff.get("data_drive_fallback", "drop")),  # missing: runs before DECISIONS_S6 3b dropped
        lambda_kin=float(run_eff.get("weight_smoothing_kin", 0.0)),
        lambda_tf=float(run_eff.get("weight_smoothing_tf", 0.0)), log=logger)
    df_prot, df_rna, df_pho = drop_driven_observations(tf_info, df_prot, df_rna, df_pho, log=logger)

    df_prot = df_prot[df_prot["protein"].isin(idx.proteins)].copy()
    df_rna = df_rna[df_rna["protein"].isin(idx.proteins)].copy()
    df_pho = df_pho[df_pho["protein"].isin(idx.proteins)].copy()

    df_prot_kin = df_prot_raw[df_prot_raw["protein"].isin(idx.kinases)].copy()
    kin_in = KinaseInput(idx.kinases, df_prot_kin)

    weight_cfg = build_weight_functions(
        method_protein=WEIGHTING_METHOD_PROTEIN,
        method_rna=WEIGHTING_METHOD_RNA,
        time_grid=TIME_POINTS_PROTEIN,
    )
    logger.info("[PosteriorWorker] Protein weighting scheme: %s", weight_cfg["protein"])
    logger.info("[PosteriorWorker] RNA weighting scheme: %s", weight_cfg["rna"])

    df_prot["w"] = 1.0
    df_rna["w"] = 1.0

    W_global = build_W_parallel(df_kin, idx, n_cores=int(args.cores))
    tf_mat = build_tf_matrix(
        df_tf_model,
        idx,
        tf_beta_map=tf_beta_map,
        kin_beta_map=kin_beta_map,
    )

    tf_deg = np.asarray(np.abs(tf_mat).sum(axis=1)).ravel().astype(np.float64)
    tf_deg[tf_deg < 1e-12] = 1.0

    c_k_init = np.array([max(0.01, float(kin_beta_map.get(k, 1.0))) for k in idx.kinases])

    defaults = {
        "c_k": c_k_init,
        "A_i": np.ones(idx.N),
        "B_i": np.full(idx.N, 0.05),
        "C_i": np.full(idx.N, 0.5),
        "D_i": np.full(idx.N, 0.05),
        "Dp_i": np.full(idx.total_sites, 0.1),
        "E_i": np.ones(idx.N),
        "tf_scale": 1.0,
    }

    sys_obj = System(idx, W_global, tf_mat, kin_in, defaults, tf_deg)
    attach_tf_drive(sys_obj, idx, tf_info)

    # T1.2: the run's own initial-condition policy (missing = "data").
    sys_obj.ic_policy = str(run_eff.get("initial_condition_policy", "data"))
    sys_obj.steady_state_tol = float(run_eff.get("steady_state_tol", 1e-8))

    if args.use_initial_condition_from_data:
        sys_obj.attach_initial_condition_data(
            df_prot=df_prot,
            df_rna=df_rna,
            df_pho=df_pho,
        )
        sys_obj.set_initial_conditions()

    return SimpleNamespace(idx=idx, df_kin=df_kin, df_tf_model=df_tf_model, tf_info=tf_info, df_prot=df_prot,
                           df_rna=df_rna, df_pho=df_pho, kin_in=kin_in, W_global=W_global, tf_mat=tf_mat, tf_deg=tf_deg,
                           defaults=defaults, sys=sys_obj, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map)


def load_run_system(run_dir, *, params_file: str = "fitted_params_picked.json", cores: int = 1):
    """The fitted System of a finished run (its network per build_run_system, its fitted parameters), from the run's
    metadata.json (command_arguments) and recorded settings. Input paths are the run's; relative ones resolve against
    the working directory, as in the run (KNOWN_ISSUES N37)."""
    import json as _json

    from networkmodel.run_settings import load_run_settings

    run_dir = Path(run_dir)
    meta = _json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    ca = meta["command_arguments"]
    run_eff = load_run_settings(run_dir)
    args = SimpleNamespace(**{k: ca[k] for k in ("kinase_net", "tf_net", "ms", "rna", "phospho", "kinopt", "tfopt")},
                           output_dir=str(run_dir), cores=int(cores),
                           normalize_fc_steady=bool(ca.get("normalize_fc_steady", False)),
                           use_initial_condition_from_data=bool(ca.get("use_initial_condition_from_data", False)))
    cfg = {}
    pruned = run_dir / "networkpruning" / "pruned_network_for_workers.csv"
    if ca.get("enable_network_preprocessing") and pruned.is_file():
        cfg["preprocessed_kinase_net"] = str(pruned)
    net = build_run_system(args, cfg, run_eff)
    fitted = _json.loads((run_dir / params_file).read_text(encoding="utf-8"))
    net.sys.update(**{k: (np.asarray(v, dtype=np.float64) if k != "tf_scale" else float(np.ravel(v)[0]))
                      for k, v in fitted.items() if k in net.defaults})
    net.run_settings = run_eff
    return net


def build_networkmodel_posterior_context(run_config_path: str | Path, chain_output_dir: str | Path,
                                        *, prior_off: bool = False) -> InferenceContext:
    """Rebuild an InferenceContext from saved posterior run config.

    This function intentionally reconstructs the objective in a fresh process. ``prior_off=True`` rebuilds the
    data-only objective (prior weight 0), used by the profile likelihood (DECISIONS_C1 item 1).
    """
    run_config_path = Path(run_config_path)
    with open(run_config_path) as f:
        cfg = json.load(f)

    base_output_dir = Path(cfg["output_dir"])
    payload_dir = Path(cfg["payload_dir"])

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
        phospho=cfg["phospho"],
        kinopt=cfg["kinopt"],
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

    loss_data["prot_base_idx"] = baseline_index(solver_times, "protein", run_eff["baseline_times"])
    loss_data["rna_base_idx"] = baseline_index(solver_times, "rna", run_eff["baseline_times"])
    loss_data["pho_base_idx"] = baseline_index(solver_times, "phospho", run_eff["baseline_times"])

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


def write_posterior_payload(
        *,
        ctx: InferenceContext,
        runner_args,
        lambdas: dict,
        output_dir: str | Path,
) -> Path:
    """Write posterior payload needed by standalone posterior worker."""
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
        "phospho": str(runner_args.phospho),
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
