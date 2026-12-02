#! usr/bin/python

"""Run the command-line networkmodel workflow: load data, build topology, optimize parameters, write outputs.

Entry point: ``main`` (``pixi run networkmodel``). ``parse_runtime_args`` reads ``--conf`` first, loads that config
(``load_networkmodel_config``) and builds the full parser from its values (``build_parser``);
``initialize_run_contract`` creates the result directory and its provenance files. ``main`` then builds the network
and System (``PosteriorObjective.build_run_system``), the bounds, the prior and the objective
(``GlobalODEScalarObjective``), runs the fit (single start or multistart), the optional hyperparameter scan, profile
likelihood, posterior sampling and sensitivity analysis, and exports the picked solution. The networkmodel runtime
modules are imported only after the config is selected (``_import_runtime_dependencies``); importing this module runs
no workflow.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

POSTERIOR_NUM_CHAINS_ENV = os.environ.get("POSTERIOR_NUM_CHAINS", "8")

os.environ.setdefault(
    "XLA_FLAGS",
    (
        f"--xla_force_host_platform_device_count={POSTERIOR_NUM_CHAINS_ENV} "
        "--xla_cpu_multi_thread_eigen=false "
        "intra_op_parallelism_threads=1"
    ),
)

import argparse
import atexit
import importlib
import json
import logging
import pickle
import sys
import multiprocessing as mp
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"
NETWORKMODEL_CONFIG_ENV = "PHOSKINTIME_NETWORKMODEL_CONFIG"

logger = logging.getLogger(__name__)
global problem


@atexit.register
def _close_log_handlers():
    """Flush and close every handler of the root logger (registered with atexit); errors are ignored."""
    lg = logging.getLogger()
    for h in list(lg.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass


def _jsonable_runtime(value: Any) -> Any:
    """Convert runtime configuration values to JSON/YAML-safe primitives."""
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _jsonable_runtime(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable_runtime(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable_runtime(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _as_bool(value: Any) -> bool:
    """A bool as is; a string is True for 1/true/yes/y/on (case-insensitive); anything else by ``bool()``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _default_config_path() -> Path:
    """The repository's config.toml (``DEFAULT_CONFIG_PATH``)."""
    return DEFAULT_CONFIG_PATH


def parse_config_path(argv: list[str] | None = None) -> Path | None:
    """Parse only --conf so selected config is known before defaults are resolved.

    Args:
        argv (list[str] | None): Command-line arguments; None reads ``sys.argv``.

    Returns:
        Path | None: The ``--conf`` path (user-expanded), or None when not given.
    """
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--conf", default=None)
    known, _ = pre_parser.parse_known_args(argv)
    return Path(known.conf).expanduser() if known.conf else None


def _resolve_config_path(conf_path: Path | None) -> Path:
    """The absolute config path: ``conf_path``, or the default config when None."""
    return (conf_path or _default_config_path()).expanduser().resolve()


def load_networkmodel_config(conf_path: Path | None):
    """Load selected networkmodel config and expose it to networkmodel.config importers.

    Sets the ``PHOSKINTIME_NETWORKMODEL_CONFIG`` environment variable to the resolved path and reloads
    ``networkmodel.config`` when it is already imported.

    Args:
        conf_path (Path | None): The selected config file; None uses the default config.toml.

    Returns:
        The config object of ``config_loader.load_config_toml``.
    """
    resolved = _resolve_config_path(conf_path)
    os.environ[NETWORKMODEL_CONFIG_ENV] = str(resolved)
    if "networkmodel.config" in sys.modules:
        importlib.reload(sys.modules["networkmodel.config"])
    from config_loader import load_config_toml

    return load_config_toml(resolved)


def _model_code(model: Any) -> int:
    """Model code of a model name: distributive 0, sequential/successive 1, combinatorial 2, saturating 4 (also for
    unknown names); an int is returned as is."""
    if isinstance(model, int):
        return model
    name = str(model).strip().lower()
    mapping = {"distributive": 0, "sequential": 1, "successive": 1, "combinatorial": 2, "saturating": 4,
               "saturation": 4}
    return mapping.get(name, 4)


def _config_defaults(config: Any, resolved_config_path: Path, supplied_conf_path: Path | None) -> dict[str, Any]:
    """The parser defaults and config-only settings taken from the loaded config (plus config-path provenance)."""
    default_path = _default_config_path().resolve()
    return {
        "conf": str(supplied_conf_path) if supplied_conf_path is not None else None,
        "resolved_config_path": str(resolved_config_path),
        "config_source": "custom" if supplied_conf_path is not None and resolved_config_path != default_path else "default",
        "kinase_net": config.kinase_net,
        "tf_net": config.tf_net,
        "ms": config.ms_data,
        "rna": config.rna_data,
        "kinopt": config.kinopt_results,
        "tfopt": config.tfopt_results,
        "output_dir": config.results_dir,
        "cores": config.cores,
        "max_iter": config.maximum_iterations,
        "seed": config.seed,
        "lambda_prior": config.regularization_lambda,
        "parameterisation": getattr(config, "parameterisation", "softplus"),
        "initial_condition_policy": getattr(config, "initial_condition_policy", "data"),
        "steady_state_tol": getattr(config, "steady_state_tol", 1e-8),
        "observable_scaling": getattr(config, "observable_scaling", "fold_change"),
        **dict(getattr(config, "options", {}) or {}),  # networkmodel.options registry (validated by the loader)
        "prior_file": getattr(config, "prior_file", ""),
        "lambda_protein": config.regularization_protein,
        "lambda_rna": config.regularization_rna,
        "lambda_phospho": config.regularization_phospho,
        "normalize_fc_steady": _as_bool(config.normalize_fc_steady),
        "use_initial_condition_from_data": _as_bool(config.use_initial_condition_from_data),
        "scan": _as_bool(config.hyperparam_scan),
        "sensitivity": _as_bool(config.sensitivity_analysis),
        "solver": "jaxopt",
        "app_name": getattr(config, "app_name", "Phoskintime-Global"),
        "version": getattr(config, "version", "0.1.0"),
        "parent_package": getattr(config, "parent_package", "phoskintime"),
        "citation": getattr(config, "citation", ""),
        "doi": getattr(config, "doi", ""),
        "github_url": getattr(config, "github_url", ""),
        "docs_url": getattr(config, "docs_url", ""),
        "available_models": tuple(getattr(config, "available_models", ()) or ()),
        "model": getattr(config, "model", "combinatorial"),
        "model_code": _model_code(getattr(config, "model", "combinatorial")),
        "time_points_protein": config.time_points_prot,
        "time_points_rna": config.time_points_rna,
        "time_points_phospho": config.time_points_phospho,
        "weighting_method_protein": getattr(config, "weighting_method_protein", "uniform"),
        "weighting_method_rna": getattr(config, "weighting_method_rna", "uniform"),
        "sensitivity_metric": getattr(config, "sensitivity_metric", "total_signal"),
        "n_starts": int(getattr(config, "n_starts", 1)),
        "optimizer": str(getattr(config, "optimizer", "projected_gradient")),
        "profile_likelihood": _as_bool(getattr(config, "profile_likelihood", False)),
        "profile_indices": str(getattr(config, "profile_indices", "")),
        "profile_grid_size": int(getattr(config, "profile_grid_size", 10)),
        "posterior_sampling": _as_bool(getattr(config, "posterior_sampling", False)),
        "posterior_num_warmup": int(getattr(config, "posterior_num_warmup", 20)),
        "posterior_num_samples": int(getattr(config, "posterior_num_samples", 30)),
        "enable_hyperedge_preprocessing": _as_bool(getattr(config, "enable_hyperedge_preprocessing", False)),
        "hyperedge_preprocessing_output_subdir": str(
            getattr(config, "hyperedge_preprocessing_output_subdir", "networkpruning")),
        "hyperedge_discovery_threshold": float(getattr(config, "hyperedge_discovery_threshold", 0.0)),
        "hyperedge_pruning_threshold": float(getattr(config, "hyperedge_pruning_threshold", 0.0)),
        "hyperedge_motif_detection": _as_bool(getattr(config, "hyperedge_motif_detection", True)),
        "hyperedge_sparse_tensor_export": _as_bool(getattr(config, "hyperedge_sparse_tensor_export", True)),
        "hyperedge_identifiability_preprocessing": _as_bool(
            getattr(config, "hyperedge_identifiability_preprocessing", True)),
        "hyperedge_max_triplets": getattr(config, "hyperedge_max_triplets", None),
        "hyperedge_batch_size": int(getattr(config, "hyperedge_batch_size", 65536)),
        "hyperedge_plot_generation": _as_bool(getattr(config, "hyperedge_plot_generation", True)),
        "hyperedge_csv_export": _as_bool(getattr(config, "hyperedge_csv_export", True)),
        "enable_pinn": _as_bool(getattr(config, "enable_pinn", False)),
        "pinn_mode": str(getattr(config, "pinn_mode", "off")),
        "pinn_hidden_size": int(getattr(config, "pinn_hidden_size", 32)),
        "pinn_depth": int(getattr(config, "pinn_depth", 2)),
        "pinn_activation": str(getattr(config, "pinn_activation", "tanh")),
        "pinn_output_scale": float(getattr(config, "pinn_output_scale", 1e-2)),
        "pinn_weight_bound": float(getattr(config, "pinn_weight_bound", 0.25)),
        "pinn_l2_regularization": float(getattr(config, "pinn_l2_regularization", 1e-6)),
        "pinn_t_scale": float(getattr(config, "pinn_t_scale", 1.0)),
        "pinn_y_scale": float(getattr(config, "pinn_y_scale", 1.0)),
        "pinn_seed": int(getattr(config, "pinn_seed", getattr(config, "seed", 0))),
        "raw_config": config,
    }


def build_parser(config_defaults: dict[str, Any]) -> argparse.ArgumentParser:
    """Build the full parser after config-backed defaults are known.

    Includes one flag per registered run option (``networkmodel.options.add_arguments``).

    Args:
        config_defaults (dict[str, Any]): Defaults from the selected config.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", default=config_defaults["conf"],
                        help="Path to TOML config used for networkmodel defaults.")
    parser.add_argument("--kinase-net", default=config_defaults["kinase_net"])
    parser.add_argument("--tf-net", default=config_defaults["tf_net"])
    parser.add_argument("--ms", default=config_defaults["ms"])
    parser.add_argument("--rna", default=config_defaults["rna"])
    parser.add_argument("--kinopt", default=config_defaults["kinopt"])
    parser.add_argument("--tfopt", default=config_defaults["tfopt"])
    parser.add_argument("--output-dir", "--outdir", dest="output_dir", default=config_defaults["output_dir"])
    parser.add_argument("--cores", type=int, default=config_defaults["cores"])
    parser.add_argument("--max-iter", "--n-gen", dest="max_iter", type=int, default=config_defaults["max_iter"],
                        help="Iteration limit of the ProjectedGradient optimizer (--n-gen: former name).")
    parser.add_argument("--seed", type=int, default=config_defaults["seed"])
    parser.add_argument("--lambda-prior", type=float, default=config_defaults["lambda_prior"])
    parser.add_argument("--parameterisation", choices=["softplus", "log"],
                        default=config_defaults.get("parameterisation", "softplus"),
                        help="Optimizer coordinate of the positive parameters: softplus (default) or log (T1.1).")
    parser.add_argument("--initial-condition-policy", choices=["data", "steady_state_all"],
                        default=config_defaults.get("initial_condition_policy", "data"),
                        help="Initial state: data-built (default) or the steady state of all states under the "
                             "pre-stimulus drive (T1.2).")
    parser.add_argument("--steady-state-tol", type=float,
                        default=config_defaults.get("steady_state_tol", 1e-8),
                        help="Accepted max |dy/dt| of the steady state (steady_state_all).")
    parser.add_argument("--observable-scaling", choices=["fold_change", "analytic_scale", "analytic_scale_offset"],
                        default=config_defaults.get("observable_scaling", "fold_change"),
                        help="Model observable: fold change against the baseline time (default), or an analytic scale "
                             "(and offset) per series, computed in closed form at every evaluation (T1.3).")
    from networkmodel.options import add_arguments as _add_option_arguments

    _add_option_arguments(parser, config_defaults)  # every registered run option (networkmodel.options)
    parser.add_argument("--prior-file", default=config_defaults.get("prior_file", ""),
                        help="Priors file (PRIOR-A, networkmodel/priors.py); relative paths are resolved against the "
                             "config file's folder. Default: priors_lognormal.toml (PRIOR-B; priors_legacy.toml = v0.6.0).")
    parser.add_argument("--lambda-protein", type=float, default=config_defaults["lambda_protein"])
    parser.add_argument("--lambda-rna", type=float, default=config_defaults["lambda_rna"])
    parser.add_argument("--lambda-phospho", type=float, default=config_defaults["lambda_phospho"])
    parser.add_argument("--normalize-fc-steady", action="store_true", default=config_defaults["normalize_fc_steady"])
    parser.add_argument("--use-initial-condition-from-data", action="store_true",
                        default=config_defaults["use_initial_condition_from_data"])
    parser.add_argument("--scan", action="store_true",
                        help="Run a hyperparameter scan using Optuna to find the best regularization parameters.",
                        default=config_defaults["scan"])
    parser.add_argument("--sensitivity", action="store_true", help="Run a sensitivity analysis after optimization.",
                        default=config_defaults["sensitivity"])
    parser.add_argument("--optimizer", type=lambda s: str(s).strip().lower().replace("scipy_slsqp", "scipy-slsqp"),
                        choices=["projected_gradient", "lbfgsb", "scipy-slsqp"],
                        default=config_defaults["optimizer"],
                        help="Bounded optimizer of the fit (networkmodel.optimizers): lbfgsb (default; scipy "
                             "L-BFGS-B, stops on ftol/pgtol), projected_gradient (jaxopt, maxiter = max_iter) or "
                             "scipy-slsqp (scipy SLSQP with the exact JAX gradient, as KinOpt/TFOpt).")
    parser.add_argument("--solver", type=str, choices=["jaxopt", "pymoo", "optuna"], default=config_defaults["solver"],
                        help="Choice of optimization solver. Legacy pymoo/optuna values map to jaxopt.")
    parser.add_argument("--enable-network-preprocessing", "--enable-hyperedge-preprocessing",
                        dest="enable_network_preprocessing", action="store_true",
                        default=config_defaults["enable_hyperedge_preprocessing"],
                        help="Enable optional pure-JAX hyperedge/network preprocessing before model construction.")
    parser.add_argument("--network-preprocessing-output-subdir",
                        default=config_defaults["hyperedge_preprocessing_output_subdir"],
                        help="Output subdirectory for optional network preprocessing tables and plots.")
    parser.add_argument("--network-preprocessing-discovery-threshold", type=float,
                        default=config_defaults["hyperedge_discovery_threshold"],
                        help="Minimum hyperedge discovery score considered by preprocessing.")
    parser.add_argument("--network-preprocessing-min-score", "--network-preprocessing-pruning-threshold",
                        dest="network_preprocessing_min_score", type=float,
                        default=config_defaults["hyperedge_pruning_threshold"],
                        help="Minimum hyperedge score retained when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-min-support", type=int, default=1,
                        help="Minimum duplicate/source support retained when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-max-triplets", type=int,
                        default=config_defaults["hyperedge_max_triplets"],
                        help="Optional maximum retained triplet count when network preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-batch-size", type=int, default=config_defaults["hyperedge_batch_size"],
                        help="Batch size for optional preprocessing kernels.")
    parser.add_argument("--disable-network-preprocessing-motifs", dest="network_preprocessing_enable_motifs",
                        action="store_false", default=config_defaults["hyperedge_motif_detection"],
                        help="Disable motif detection in optional network preprocessing.")
    parser.add_argument("--disable-network-preprocessing-identifiability",
                        dest="network_preprocessing_enable_identifiability",
                        action="store_false", default=config_defaults["hyperedge_identifiability_preprocessing"],
                        help="Disable identifiability preprocessing diagnostics.")
    parser.add_argument("--disable-network-preprocessing-sparse-export",
                        dest="network_preprocessing_export_sparse_tensor",
                        action="store_false", default=config_defaults["hyperedge_sparse_tensor_export"],
                        help="Disable sparse tensor CSV/NPZ export.")
    parser.add_argument("--disable-network-preprocessing-plots", dest="network_preprocessing_generate_plots",
                        action="store_false", default=config_defaults["hyperedge_plot_generation"],
                        help="Disable preprocessing plot generation.")
    parser.add_argument("--disable-network-preprocessing-csv", dest="network_preprocessing_export_csv",
                        action="store_false", default=config_defaults["hyperedge_csv_export"],
                        help="Disable preprocessing CSV/JSON export.")
    parser.add_argument("--network-preprocessing-prune-missing-observations", action="store_true", default=False,
                        help="Prune triplets missing phosphosite or kinase observation support when preprocessing is enabled.")
    parser.add_argument("--network-preprocessing-keep-self-loops", action="store_true", default=False,
                        help="Keep kinase self-loop triplets during optional network preprocessing.")
    parser.add_argument("--enable-pinn", action="store_true", default=config_defaults["enable_pinn"],
                        help="Enable optional networkmodel PINN/NeuralODE objective.")
    parser.add_argument("--pinn-mode", choices=["off", "hybrid", "neuralode"],
                        default=config_defaults["pinn_mode"],
                        help="PINN mode: off, hybrid, or neuralode.")
    parser.add_argument("--pinn-hidden-size", type=int, default=config_defaults["pinn_hidden_size"])
    parser.add_argument("--pinn-depth", type=int, default=config_defaults["pinn_depth"])
    parser.add_argument("--pinn-activation", type=str, default=config_defaults["pinn_activation"])
    parser.add_argument("--pinn-output-scale", type=float, default=config_defaults["pinn_output_scale"])
    parser.add_argument("--pinn-weight-bound", type=float, default=config_defaults["pinn_weight_bound"])
    parser.add_argument("--pinn-l2-regularization", type=float, default=config_defaults["pinn_l2_regularization"])
    parser.add_argument("--pinn-t-scale", type=float, default=config_defaults["pinn_t_scale"])
    parser.add_argument("--pinn-y-scale", type=float, default=config_defaults["pinn_y_scale"])
    parser.add_argument("--pinn-seed", type=int, default=config_defaults["pinn_seed"])
    parser.add_argument("--export-time-resolved", action="store_true", default=False,
                        help="Also write <output-dir>/time_resolved/: every model quantity at the knot times and on a "
                             "continuous grid (networkmodel.time_resolved; off by default).")
    parser.add_argument("--export-fluxes", action="store_true", default=False,
                        help="With --export-time-resolved: also write the per-transition fluxes.")
    parser.add_argument("--no-bundle", dest="bundle", action="store_false", default=True,
                        help="Do not write the run bundle <run>/<run name>.pkt.zip at the end of the run "
                             "(phoskintime-vis reads it; write it later with `phoskintime bundle create <run>`).")
    return parser


def resolve_runtime_config(args: argparse.Namespace, config_defaults: dict[str, Any]) -> argparse.Namespace:
    """Attach selected-config metadata and config-only defaults to parsed args.

    Args:
        args (argparse.Namespace): The parsed arguments (modified in place).
        config_defaults (dict[str, Any]): Defaults from the selected config; keys absent from ``args`` are set.

    Returns:
        argparse.Namespace: ``args``.
    """
    for key, value in config_defaults.items():
        if key not in vars(args):
            setattr(args, key, value)
    return args


def parse_runtime_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse --conf first, load that config, then parse all args with selected defaults.

    Args:
        argv (list[str] | None): Command-line arguments; None reads ``sys.argv``.

    Returns:
        tuple[argparse.Namespace, dict[str, Any]]: The arguments (with the config-only defaults attached) and the
        config defaults.
    """
    supplied_conf_path = parse_config_path(argv)
    resolved_config_path = _resolve_config_path(supplied_conf_path)
    config = load_networkmodel_config(supplied_conf_path)
    defaults = _config_defaults(config, resolved_config_path, supplied_conf_path)
    parser = build_parser(defaults)
    args = parser.parse_args(argv)
    return resolve_runtime_config(args, defaults), defaults


def _runtime_metadata_extra(args: argparse.Namespace) -> dict[str, Any]:
    """Config provenance, effective inputs and requested settings of the run for metadata.json."""
    return {
        "supplied_config_path": args.conf,
        "resolved_config_path": args.resolved_config_path,
        "config_source": args.config_source,
        "effective_inputs": {
            "kinase_net": args.kinase_net,
            "tf_net": args.tf_net,
            "ms": args.ms,
            "rna": args.rna,
            "kinopt": args.kinopt,
            "tfopt": args.tfopt,
        },
        "effective_settings": {
            "output_dir": args.output_dir,
            "cores": args.cores,
            "max_iter": args.max_iter,
            "seed": args.seed,
            "solver": args.solver,
            "lambda_prior": args.lambda_prior,
            "lambda_protein": args.lambda_protein,
            "lambda_rna": args.lambda_rna,
            "lambda_phospho": args.lambda_phospho,
            "normalize_fc_steady": args.normalize_fc_steady,
            "use_initial_condition_from_data": args.use_initial_condition_from_data,
            "scan": args.scan,
            "sensitivity": args.sensitivity,
            "model": args.model,
            "model_code": args.model_code,
            "time_points_protein": args.time_points_protein,
            "time_points_rna": args.time_points_rna,
            "time_points_phospho": args.time_points_phospho,
            "n_starts": args.n_starts,
            "optimizer": args.optimizer,
            "profile_likelihood": args.profile_likelihood,
            "posterior_sampling": args.posterior_sampling,
            "enable_hyperedge_preprocessing": args.enable_network_preprocessing,
            "hyperedge_preprocessing_output_subdir": args.network_preprocessing_output_subdir,
            "hyperedge_discovery_threshold": args.network_preprocessing_discovery_threshold,
            "hyperedge_pruning_threshold": args.network_preprocessing_min_score,
            "hyperedge_motif_detection": args.network_preprocessing_enable_motifs,
            "hyperedge_sparse_tensor_export": args.network_preprocessing_export_sparse_tensor,
            "hyperedge_identifiability_preprocessing": args.network_preprocessing_enable_identifiability,
            "hyperedge_max_triplets": args.network_preprocessing_max_triplets,
            "hyperedge_batch_size": args.network_preprocessing_batch_size,
            "hyperedge_plot_generation": args.network_preprocessing_generate_plots,
            "hyperedge_csv_export": args.network_preprocessing_export_csv,
            "enable_pinn": args.enable_pinn,
            "pinn_mode": args.pinn_mode,
            "pinn_hidden_size": args.pinn_hidden_size,
            "pinn_depth": args.pinn_depth,
            "pinn_activation": args.pinn_activation,
            "pinn_output_scale": args.pinn_output_scale,
            "pinn_weight_bound": args.pinn_weight_bound,
            "pinn_l2_regularization": args.pinn_l2_regularization,
            "pinn_t_scale": args.pinn_t_scale,
            "pinn_y_scale": args.pinn_y_scale,
            "pinn_seed": args.pinn_seed,
        },
    }


def _record_effective_settings(args, custom_bounds, slices, xl, xu, weight_cfg) -> None:
    """Write the settings this run actually uses into ``metadata.json["effective_settings"]`` (META).

    These are the values in force in the code path, not the requested config values (those are in
    config_resolved.yaml).
    """
    from dataclasses import asdict

    import numpy as np

    from common.results import update_metadata
    from networkmodel.backend import networkmodel_solver_config
    from networkmodel.config import SCALING_METHOD
    import networkmodel.config as _nmc
    from networkmodel.SteadyStateAnalysis import STEADY_STATE_SOLVER_SETTINGS
    from networkmodel.simulate import EXPORT_SOLVER_SETTINGS

    bounds = {}
    for name, sl in slices.items():
        if isinstance(sl, slice) and sl.stop > sl.start:
            entry = {"raw_lower_min": float(np.min(xl[sl])), "raw_upper_max": float(np.max(xu[sl]))}
            if name in custom_bounds:
                lo, hi = custom_bounds[name]
                entry.update({"physical_lower": float(lo), "physical_upper": float(hi)})
            bounds[name] = entry
    # Merge into the existing effective_settings block (written by initialize_run_contract), never replace it.
    import json as _json
    from pathlib import Path as _Path

    _meta_path = _Path(args.output_dir) / "metadata.json"
    _existing = {}
    if _meta_path.is_file():
        _existing = dict(_json.loads(_meta_path.read_text(encoding="utf-8")).get("effective_settings") or {})
    update_metadata(args.output_dir, {"effective_settings": _existing | {
        "loss_function": ("weighted mean squared error per modality (protein, RNA, phospho) + lambda_prior * prior "
                          "penalty (networkmodel.backend objective)"
                          if getattr(args, "observation_model", "linear_fc_mse") == "linear_fc_mse" else
                          "-log likelihood of ln fold changes, z ~ N(z_hat, sigma_m^2) per modality, sigma_m "
                          f"{getattr(args, 'noise_sigma', 'profiled')} (networkmodel.backend.log_fc_gaussian_nll) + "
                          "the priors file's -log density (mode 'likelihood'); LK-1"),
        "lambdas": {"protein": float(args.lambda_protein), "rna": float(args.lambda_rna),
                    "phospho": float(args.lambda_phospho), "prior": float(args.lambda_prior)},
        "solver_fit": asdict(networkmodel_solver_config()),
        "solver_export_observation_times": dict(EXPORT_SOLVER_SETTINGS),
        "solver_steady_state": dict(STEADY_STATE_SOLVER_SETTINGS),
        "bounds_source": "networkmodel.utils.calculate_bio_bounds (data-derived)",
        "bounds": bounds,
        "weighting": {"protein": str(weight_cfg.get("protein")), "rna": str(weight_cfg.get("rna"))},
        "scaling_method": str(SCALING_METHOD),
        "fc_baseline_near_zero": float(_nmc.FC_BASELINE_NEAR_ZERO),
        "time_points": {layer: [float(x) for x in getattr(args, f"time_points_{layer}", default)]
                        for layer, default in (("protein", _nmc.TIME_POINTS_PROTEIN), ("rna", _nmc.TIME_POINTS_RNA),
                                               ("phospho", _nmc.TIME_POINTS_PHOSPHO))},
        "baseline_times": {k: float(v) for k, v in (getattr(args, "baseline_times", None) or __import__(
            "networkmodel.baselines", fromlist=["x"]).BASELINE_TIMES).items()},
        "kinase_drive": "monotone cubic Hermite (PCHIP, Fritsch-Carlson) through the kinase knots, shared by fit and "
                        "export (networkmodel.kinase_drive); first value held before the first knot; no jump_ts",
        "drive_extrapolation": str(_nmc.DRIVE_EXTRAPOLATION),
        "drive_baseline_tau": float(_nmc.DRIVE_BASELINE_TAU),
        "parameterisation": str(getattr(args, "parameterisation", "softplus")),
        # recorded only when not the default (a missing key means "data"; T1.2)
        **({} if getattr(args, "initial_condition_policy", "data") == "data" else
           {"initial_condition_policy": str(args.initial_condition_policy),
            "steady_state_tol": float(args.steady_state_tol)}),
        **({} if getattr(args, "observable_scaling", "fold_change") == "fold_change" else
           {"observable_scaling": str(args.observable_scaling)}),
        "tf_orphan_policy": str(getattr(args, "tf_orphan_policy", "proxy")),
        "tf_data_drive_measurement": str(getattr(args, "tf_data_drive_measurement", "mrna")),
        "data_drive_fallback": str(getattr(args, "data_drive_fallback", "state")),
        "weight_smoothing_kin": float(getattr(args, "weight_smoothing_kin", 0.0)),
        "weight_smoothing_tf": float(getattr(args, "weight_smoothing_tf", 0.0)),
        # every registered run option as the run uses it (networkmodel.options); rebuilds read them from here
        "options": __import__("networkmodel.options", fromlist=["x"]).effective(args),
        "seeds": {"seed": int(args.seed), "pinn_seed": int(getattr(args, "pinn_seed", args.seed))},
        "optimizer": str(getattr(args, "optimizer", "projected_gradient")),
        "optimizer_criteria": (
            __import__("networkmodel.optimizers", fromlist=["x"]).criteria_record(
                str(getattr(args, "optimizer", "projected_gradient")), maxiter=int(getattr(args, "max_iter", 0)),
                options=__import__("networkmodel.options", fromlist=["x"]).effective(args))),
        "model_code": int(args.model_code) if hasattr(args, "model_code") else None,
    }})


POSTERIOR_DISABLED_MESSAGE = (
    "Posterior sampling needs observation_model = 'log_fc_gaussian' (LK-2): the legacy data term (sum of modality "
    "MSEs) is not a normalized likelihood (one shared sigma, no N*log(sigma) term; see KNOWN_ISSUES.md N6), so its "
    "samples would not be a posterior. Set observation_model = 'log_fc_gaussian' with a priors file in mode "
    "'likelihood' (priors_likelihood.toml), or posterior_sampling = false."
)


def check_posterior_disabled(args: argparse.Namespace) -> None:
    """N6: refuse posterior sampling before any work is done unless the run uses the LK-1 likelihood (LK-2).

    Args:
        args (argparse.Namespace): The run's arguments (posterior_sampling, observation_model).

    Raises:
        ValueError: If posterior sampling is requested with an observation model other than "log_fc_gaussian".
    """
    if bool(getattr(args, "posterior_sampling", False)) and \
            str(getattr(args, "observation_model", "linear_fc_mse")) != "log_fc_gaussian":
        raise ValueError(POSTERIOR_DISABLED_MESSAGE)


def _empirical_bayes_pooling(args, prior, make_problem, theta0, xl, xu, fixed_mask, mode, parameter_names):
    """Run the empirical-Bayes outer loop (networkmodel.empirical_bayes) with the run's usual fit as the inner step;
    records metadata "pooling" and returns (prior at the final mu, tau; warm start of the final fit)."""
    import jax.numpy as jnp
    from common.results import update_metadata
    from networkmodel import parameterisation as P
    from networkmodel.empirical_bayes import EmpiricalBayesError, fit_pools

    kappa = (prior.calibration or {}).get("kappa_1")
    if prior.mode != "penalty" or prior.aggregation != "sum" or kappa is None:
        raise ValueError("pooling = 'empirical_bayes' needs mode 'penalty', aggregation 'sum' and strength "
                         "'pseudo_observation' in the priors file (the Laplace step needs likelihood units)")

    def _fit(problem, theta_start, label):
        """Inner fit of the outer loop: a single solve, or the run's multistart; returns (theta, objective)."""
        if args.n_starts <= 1:
            best_x, _, best_f = problem.solve(theta_start, maxiter=args.max_iter)
            return np.asarray(best_x, float), float(best_f)
        out = os.path.join(args.output_dir, "empirical_bayes", label)
        ctx = InferenceContext(objective_fun=problem.objective, theta0=theta_start, lower=xl, upper=xu, mode=mode,
                               output_dir=out, parameter_names=parameter_names, maxiter=args.max_iter, tol=1e-6,
                               optimizer=args.optimizer)
        ms = run_multistart(ctx, n_starts=args.n_starts, seed=args.seed, max_workers=args.cores,
                            parallel="threads" if str(getattr(args, "multistart_parallel", "threads")) == "processes"
                            else str(getattr(args, "multistart_parallel", "threads")))
        best = ms["best"].drop(columns=["start_id", "seed", "success", "selected_best"], errors="ignore").iloc[0]
        f = float(ms["summary"].loc[ms["summary"]["selected_best"], "final_objective"].iloc[0])
        return np.asarray(best.values, float)[: len(theta_start)], f

    try:
        result = fit_pools(prior, make_problem, _fit, theta0=theta0, lower=xl, upper=xu, fixed=fixed_mask,
                           kappa=float(kappa), ln_theta=lambda raw: jnp.log(P.to_physical_jax(raw)), logger=logger,
                           on_iteration=lambda rec: update_metadata(args.output_dir, {"pooling": rec}))
    except EmpiricalBayesError as exc:  # recorded, then the run fails
        if exc.record is not None:
            update_metadata(args.output_dir, {"pooling": exc.record})
        raise
    record = result["record"]
    update_metadata(args.output_dir, {"pooling": record})
    for flag in record["flags"]:
        logger.warning("[EmpiricalBayes] %s", flag)
    log = logger.info if record["converged"] else logger.warning
    log("[EmpiricalBayes] %s after %d iterations: %s", record["status"], record["iterations"],
        "; ".join(f"{g}: mu {v['mu']:.4f}, tau {v['tau']:.4f}" for g, v in record["pools"].items()))
    return result["prior"], result["theta"]


def _record_pre_equilibration(output_dir, sys, idx):
    """T1.2: write the fitted steady state and how far it and the data-built state are from rest (metadata
    "pre_equilibration"; initial_conditions_steady_state.csv). ``sys`` holds the picked parameters."""
    from common.initial_conditions import steady_state_report
    from common.results import update_metadata
    from networkmodel.backend import make_networkmodel_rhs

    rest, data = sys.y0(), sys.data_y0()
    rhs = make_networkmodel_rhs(sys)
    args = (sys.c_k, sys.A_i, sys.B_i, sys.C_i, sys.D_i, sys.Dp_i, sys.E_i,
            np.asarray([sys.tf_scale], dtype=np.float64))
    t0 = float(sys.kin.grid[0])
    f = lambda y, p: rhs(t0, y, p)  # noqa: E731
    at_rest, at_data = steady_state_report(f, rest, args), steady_state_report(f, data, args)
    update_metadata(output_dir, {"pre_equilibration": {
        "policy": "steady_state_all", "tolerance": float(sys.steady_state_tol), "drive_time": t0,
        "at_steady_state": at_rest, "at_data_state": at_data}})
    rows = []
    for i, protein in enumerate(idx.proteins):
        start = int(idx.offset_y[i])
        stop = int(idx.offset_y[i + 1]) if i + 1 < len(idx.proteins) else rest.size
        for k in range(start, stop):
            rows.append({"protein": protein, "state_index": k, "block_position": k - start,
                         "data_y0": float(data[k]), "steady_state_y0": float(rest[k])})
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "initial_conditions_steady_state.csv"), index=False)
    logger.info("[Model] Pre-equilibration at the fitted parameters: max |dy/dt| %.3g (data-built state: %.3g), "
                "largest real eigenvalue %.3g.", at_rest["max_abs_rate"], at_data["max_abs_rate"],
                at_rest["max_real_eigenvalue"])


def _record_observable_scales(output_dir, sys, idx):
    """T1.3: the fitted scales and offsets (observable_scales.csv, metadata "observable_scaling")."""
    from common.results import update_metadata
    from networkmodel.simulate import observable_scales

    scales = observable_scales(sys, idx)
    rows = [{"modality": k[0], "protein": k[1], "psite": k[2] if len(k) > 2 else "", "scale": s, "offset": b}
            for k, (s, b) in scales.items()]
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "observable_scales.csv"), index=False)
    from networkmodel.observable_scaling import S_MIN

    s_all = [s for s, _ in scales.values()]
    at_bound = [list(k) for k, (s, _) in scales.items() if s <= S_MIN * (1.0 + 1e-12)]
    update_metadata(output_dir, {"observable_scaling": {
        "mode": sys.observable_data[0]["observable_scaling"], "n_series": len(s_all),
        "scale_min": min(s_all), "scale_max": max(s_all), "n_scale_not_positive": sum(s <= 0.0 for s in s_all),
        "scale_lower_bound": S_MIN, "n_scale_at_lower_bound": len(at_bound), "series_at_lower_bound": at_bound}})
    logger.info("[Observables] %d series; scales %.4g to %.4g; %d at the lower bound %g (predicted by the offset "
                "alone).", len(s_all), min(s_all), max(s_all), len(at_bound), S_MIN)
    for k in at_bound:
        logger.warning("[Observables] series %s: scale at the lower bound %g (DECISIONS_S6 3a).", k, S_MIN)


def initialize_run_contract(args: argparse.Namespace) -> argparse.Namespace:
    """Create output/provenance files after config and CLI precedence are resolved.

    Creates the result directory, redirects module file logs to it, attaches the run logger, and writes the command,
    the resolved config and metadata.json (inputs include the CollecTRI file when ``tf_sign_source`` is "network").

    Args:
        args (argparse.Namespace): The run's arguments; ``output_dir`` is replaced by the resolved result root.

    Returns:
        argparse.Namespace: ``args``.
    """
    from common.results import attach_file_console_logger, ensure_result_dir, write_command, write_metadata, \
        write_resolved_config
    from config.logconf import setup_logger

    global logger
    from config.logconf import redirect_file_logs
    from networkmodel.config import RESULTS_DIR

    args.output_dir = str(ensure_result_dir(args.output_dir)["root"])
    # Module file logs (setup_logger(log_dir=RESULTS_DIR)) go next to this run's own log,
    # not to the configured default folder (X11). A no-op when --output-dir is the default.
    redirect_file_logs(args.output_dir, [RESULTS_DIR])
    logger = setup_logger(log_dir=args.output_dir)
    attach_file_console_logger(logger, args.output_dir)
    write_command(args.output_dir)
    write_resolved_config(args.output_dir, _jsonable_runtime(vars(args)))
    write_metadata(
        args.output_dir,
        workflow="networkmodel.runner",
        args=args,
        inputs=[args.kinase_net, args.tf_net, args.ms, args.rna, args.kinopt, args.tfopt,
                *([args.collectri] if getattr(args, "tf_sign_source", "beta") == "network" else [])],
        extra=_runtime_metadata_extra(args),
    )
    return args


def _import_runtime_dependencies() -> None:
    """Import networkmodel runtime modules only after --conf selected the config file."""
    global np, pd, run_hyperparameter_scan, run_sensitivity_analysis
    global _dump_y0, build_W_parallel, build_tf_matrix, prepare_fast_loss_data, load_data
    global Index, KinaseInput, System, GlobalODEScalarObjective, build_weight_functions
    global init_raw_params, unpack_params, simulate_and_measure, simulate_pinn_and_measure, simulate_pinn_diffrax, normalize_fc_to_t0, _base_idx
    global calculate_bio_bounds, get_optimized_sets, export_pareto_front_to_excel, plot_goodness_of_fit
    global export_results, save_gene_timeseries_plots, export_S_rates, plot_s_rates_report
    global export_kinase_activities, export_param_correlations, export_residuals, export_parameter_distributions
    global simulate_until_steady, plot_steady_state_all, steady_state_tail_report, warn_deprecated_backend_options, detect_data_mode
    global JaxoptResult, InferenceContext, run_multistart, run_profile_likelihood_standalone_processes
    global run_numpyro_posterior_standalone_processes, configure_jax_parallelism, write_posterior_payload
    global write_scalar_result_tables, frechet_distance, populate_standard_subdirs
    global run_network_diagnostics, run_parameter_diagnostics, run_trajectory_feature_export

    import numpy as np
    import pandas as pd
    from common.frechet import frechet_distance
    from common.results import populate_standard_subdirs
    from networkmodel.BayesianInference import (
        InferenceContext,
        configure_jax_parallelism,
        run_multistart,
        run_numpyro_posterior_standalone_processes,
        run_profile_likelihood_standalone_processes,
    )
    from networkmodel.BuildMatrix import build_W_parallel, build_tf_matrix
    from networkmodel.InitialConditions import _dump_y0
    from networkmodel.OptimizationProblem import GlobalODEScalarObjective, build_weight_functions
    from networkmodel.PosteriorObjective import write_posterior_payload
    from networkmodel.SteadyStateAnalysis import simulate_until_steady, plot_steady_state_all, steady_state_tail_report
    from networkmodel.backend import JaxoptResult, detect_data_mode, warn_deprecated_backend_options
    from networkmodel.cache import prepare_fast_loss_data
    from networkmodel.export import (
        export_S_rates,
        export_kinase_activities,
        export_param_correlations,
        export_pareto_front_to_excel,
        export_parameter_distributions,
        export_residuals,
        export_results,
        plot_goodness_of_fit,
        plot_s_rates_report,
        save_gene_timeseries_plots,
    )
    from networkmodel.io import load_data
    from networkmodel.mode_outputs import write_scalar_result_tables
    from networkmodel.network import Index, KinaseInput, System
    from networkmodel.params import init_raw_params, unpack_params
    from networkmodel.scan import run_hyperparameter_scan
    from networkmodel.sensitivity import run_sensitivity_analysis
    from networkmodel.simulate import simulate_and_measure, simulate_pinn_diffrax, simulate_pinn_and_measure
    from networkmodel.utils import _base_idx, calculate_bio_bounds, get_optimized_sets, normalize_fc_to_t0
    from networkmodel.Insights import (
        run_network_diagnostics,
        run_parameter_diagnostics,
        run_trajectory_feature_export,
    )

def _run_fit_multistart(ctx, args, *, payload=None, pooled_start: bool = False) -> dict:
    """The main fit's multistart, with per-start checkpoints, recorded in ``metadata.json["multistart"]`` (P4).

    Finished starts are checkpointed under ``<output_dir>/multistart_checkpoints`` (``networkmodel.multistart_checkpoint``;
    the run fingerprint covers the input files, priors, recorded settings, configuration, source and versions), so a
    rerun of the same command into the same output folder computes only the missing starts. The record holds the
    status of every start, the start kept (P3 decision 6), and ``requested`` / ``completed`` (successful starts) /
    ``failed`` / ``resumed`` (taken from checkpoints). A failed multistart is recorded (``status`` "failed", ``error``)
    and re-raised: there is no single-start fallback.

    Args:
        ctx (InferenceContext): The fit's context.
        args (argparse.Namespace): The run's arguments (output_dir, n_starts, seed, cores, optimizer,
            multistart_parallel, input paths).
        payload (str | Path | None): The run's payload (needed for multistart_parallel "processes").
        pooled_start (bool): Start 0 is the last empirical-Bayes optimum (only changes the recorded start rule).

    Returns:
        dict: The result of ``BayesianInference.run_multistart``.

    Raises:
        Exception: Whatever the multistart raised (e.g. RuntimeError when every start failed).
    """
    import pandas as pd

    from common.results import update_metadata
    from networkmodel import multistart_checkpoint

    parallel = str(getattr(args, "multistart_parallel", "threads"))
    inputs = [getattr(args, k, None) for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")]
    if getattr(args, "tf_sign_source", "beta") == "network":
        inputs.append(getattr(args, "collectri", None))
    fingerprint = multistart_checkpoint.run_fingerprint(args.output_dir, inputs)
    try:
        ms = run_multistart(ctx, n_starts=args.n_starts, seed=args.seed, max_workers=args.cores, parallel=parallel,
                            payload=payload, checkpoint=fingerprint)
    except BaseException as exc:
        update_metadata(args.output_dir, {"multistart": {
            "optimizer": args.optimizer, "n_starts": int(args.n_starts), "seed": int(args.seed),
            "requested": int(args.n_starts), "status": "failed", "error": f"{type(exc).__name__}: {exc}",
            "checkpoints": multistart_checkpoint.CHECKPOINT_DIR}})
        logger.error("[Multistart] failed (%s: %s); finished starts are kept in %s for a rerun.",
                     type(exc).__name__, exc, multistart_checkpoint.CHECKPOINT_DIR)
        raise
    # P3 decision 6: the status of every start and the start kept (lowest objective) in metadata.json.
    ms_cols = ["start_id", "convergence_status", "final_objective", "kkt_residual",
               "number_of_iterations", "stop_reason", "selected_best", "restarts", "status_before_restart",
               "optimizer_success", "max_residual", "kkt_stationarity", "kkt_passed", "accepted",
               "runtime_seconds"]
    ms_rows = ms["summary"].reindex(columns=ms_cols).to_dict(orient="records")
    n_ok = int(ms["summary"]["success"].astype(bool).sum())
    resumed = [int(i) for i in ms.get("resumed", [])]
    update_metadata(args.output_dir, {"multistart": {
        "optimizer": args.optimizer, "n_starts": int(args.n_starts), "seed": int(args.seed),
        "requested": int(args.n_starts), "completed": n_ok, "failed": int(len(ms["summary"]) - n_ok),
        "resumed": len(resumed), "resumed_start_ids": resumed, "status": "complete",
        "checkpoints": multistart_checkpoint.CHECKPOINT_DIR,
        "start_rule": ("start 0 = the last empirical-Bayes optimum (metadata pooling); " if pooled_start
                       else "start 0 = default parameters; ") + "start i >= 1 = the i-th log-uniform draw in physical space "
                      "(softplus of the raw box; DECISIONS_C1 item 3) from "
                      "numpy.random.default_rng(seed) (one stream; the per-start 'seed' column of "
                      "multistart_summary.csv is a label, not the stream seed)",
        "best_start_id": int(ms["best_start_id"]), "starts": ms_rows,
        "selection_rule": ms.get("selection_rule", "lowest objective"), "parallel": ms.get("parallel"),
        "accepted_starts": int(ms["summary"].get("accepted", pd.Series(dtype=bool)).fillna(False).sum()),
        "acceptance_rule": "optimizer success, bound residual <= 1e-10, KKT verdict passed "
                           "(networkmodel.optimizers.kkt_box)",
        "status_counts": ms["summary"]["convergence_status"].value_counts().to_dict()}})
    for r in ms_rows:
        logger.info("[Multistart] start %s: %s, objective %.10g, KKT %.3g%s", r["start_id"],
                    r["convergence_status"], r["final_objective"], r.get("kkt_residual", float("nan")),
                    " (kept)" if r["selected_best"] else "")
    return ms


def main():
    """Run the networkmodel entry point.

    Parses the command line (``parse_runtime_args``), sets the parameterisation, checks that posterior sampling is
    allowed, creates the result directory, then loads the inputs, builds the System, bounds, prior and objective, fits
    (single start or multistart), runs the requested scan, profile likelihood, posterior sampling and sensitivity
    analysis, and exports the picked solution and its diagnostics to ``args.output_dir``.

    Raises:
        ValueError: When inputs are inconsistent or unsupported (e.g. an unknown model code, posterior sampling
            without the log_fc_gaussian observation model, mismatched bound shapes).
        RuntimeError: If ``noise_var = "pilot"`` gives no positive variance estimate.
    """
    args, config_defaults = parse_runtime_args()
    from networkmodel import parameterisation as _param_mode

    _param_mode.set_mode(str(getattr(args, "parameterisation", "softplus")))  # T1.1, before any raw-coordinate use
    check_posterior_disabled(args)
    args = initialize_run_contract(args)
    _import_runtime_dependencies()

    # logger.info Arguments
    logger.info("============================================================")
    logger.info("PhosKinTime Global Model")
    logger.info("------------------------------------------------------------")
    logger.info(f"Application        : {args.app_name}")
    logger.info(f"Version            : {args.version}")
    logger.info(f"Available Models   : {args.available_models}")
    logger.info("------------------------------------------------------------")
    logger.info(f"Parent Package     : {args.parent_package}")
    logger.info(f"Citation           : {args.citation}")
    logger.info(f"DOI                : {args.doi}")
    logger.info(f"Source Code        : {args.github_url}")
    logger.info(f"Documentation      : {args.docs_url}")
    logger.info("============================================================")

    logger.info("[Solver] Using Diffrax Kvaerno Solver")

    if args.model_code == 0:
        logger.info("[Model] Using Distributive Model")
    elif args.model_code == 1:
        logger.info("[Model] Using Sequential Model")
    elif args.model_code == 2:
        logger.info("[Model] Using Combinatorial Model")
    elif args.model_code == 4:
        logger.info("[Model] Using Saturating Model")
    else:
        raise ValueError(f"Unknown MODEL value in config file: {args.model_code}")

    logger.info(f"[Args] Output directory: {args.output_dir}")
    logger.info(f"[Args] Number of cores: {args.cores}")
    logger.info(f"[Args] Iteration limit (max_iter): {args.max_iter}")
    logger.info(f"[Args] Seed: {args.seed}")
    logger.info(f"[Args] Lambda prior: {args.lambda_prior}")
    logger.info(f"[Args] Lambda protein: {args.lambda_protein}")
    logger.info(f"[Args] Lambda RNA: {args.lambda_rna}")
    logger.info(f"[Args] Lambda phospho: {args.lambda_phospho}")
    logger.info(f"[Args] Network preprocessing enabled: {args.enable_network_preprocessing}")

    # 1) Inputs → network → System: the one path shared with the rebuild (PosteriorObjective.build_run_system).
    from common.results import update_metadata
    import networkmodel.io as _nm_io
    from networkmodel.PosteriorObjective import build_run_system, live_settings
    from networkmodel.tf_orphans import run_record

    def _preprocess(df_kin, df_tf, df_prot, df_pho, df_rna):
        """Network preprocessing (``networkpruning``) of the kinase network; returns the pruned kinase table."""
        from networkpruning import NetworkPreprocessingConfig, preprocess_networkmodel_frames
        import dataclasses as _dc

        prep_config = NetworkPreprocessingConfig.from_args(args)
        if getattr(args, "network_preprocessing_keep_self_loops", False):
            prep_config = _dc.replace(prep_config, prune_self_loops=False)
        n_kin_before = len(df_kin)
        df_kin, _ = preprocess_networkmodel_frames(df_kin, df_tf, df_prot, df_pho, df_rna, config=prep_config,
                                                   output_dir=args.output_dir, logger=logger)
        worker_net_dir = Path(args.output_dir) / "networkpruning"
        worker_net_dir.mkdir(parents=True, exist_ok=True)
        worker_net_path = worker_net_dir / "pruned_network_for_workers.csv"
        df_kin.to_csv(worker_net_path, index=False)
        args.preprocessed_kinase_net = str(worker_net_path)
        logger.info("[NetworkPreprocessing] Kinase triplets retained: %d → %d", n_kin_before, len(df_kin))
        return df_kin

    net = build_run_system(args, {}, live_settings(args),
                           preprocess=_preprocess if args.enable_network_preprocessing else None, log=logger)
    # Provenance of the external KinOpt/TFOpt (and CollecTRI) files (sha256, workbook summary, per-start ensemble, or
    # "priors: none" when absent; common/external_results.py), the input counts (N37) and the scaling (N7).
    update_metadata(args.output_dir, {"external_results": list(_nm_io.EXTERNAL_RESULTS_PROVENANCE),
                                      "inputs_report": {**dict(_nm_io.INPUT_REPORT), **net.report},
                                      "scaling": {k: dict(v) for k, v in _nm_io.SCALING_REPORT.items()},
                                      "regulators": run_record(net.tf_info)})
    idx, df_kin, df_tf_model, tf_info = net.idx, net.df_kin, net.df_tf_model, net.tf_info
    df_prot, df_rna, df_pho, kin_in = net.df_prot, net.df_rna, net.df_pho, net.kin_in
    W_global, tf_mat, tf_deg, defaults, sys = net.W_global, net.tf_mat, net.tf_deg, net.defaults, net.sys
    kin_beta_map, tf_beta_map, weight_cfg = net.kin_beta_map, net.tf_beta_map, net.weight_cfg

    # N7: the scaled observations used by the fit are saved with the run (raw input files are untouched).
    _obs_dir = os.path.join(args.output_dir, "observations_scaled")
    os.makedirs(_obs_dir, exist_ok=True)
    for _name, _df in (("protein", df_prot), ("rna", df_rna), ("phospho", df_pho)):
        _df.drop(columns=["w"], errors="ignore").to_csv(os.path.join(_obs_dir, f"{_name}.csv"), index=False)

    observed_kinases = set(net.df_prot_raw.loc[net.df_prot_raw["protein"].isin(idx.kinases), "protein"].unique())
    missing_kinases = [k for k in idx.kinases if k not in observed_kinases]
    logger.info(f"[KinaseInput] Initialized with {len(idx.kinases)} kinases | "
                f"Observed trajectories: {len(idx.kinases) - len(missing_kinases)} / {len(idx.kinases)}")
    if missing_kinases:
        logger.warning(f"[KinaseInput] {len(missing_kinases)} kinases have NO observed protein FC "
                       f"(defaulting to 1.0 driver): {missing_kinases[:25]}"
                       + (" ..." if len(missing_kinases) > 25 else ""))
    logger.info(f"[Index] Model proteins: {len(idx.proteins)} | Kinases: {len(idx.kinases)} | "
                f"Total sites: {idx.total_sites}")
    logger.info("[Weights] Protein weighting scheme: %s", weight_cfg["protein"])
    logger.info("[Weights] RNA weighting scheme: %s", weight_cfg["rna"])

    run_network_diagnostics(idx=idx, W_global=W_global, tf_mat=tf_mat, kin_input=kin_in, df_kin=df_kin,
                            df_tf=df_tf_model, df_prot=df_prot, df_pho=df_pho, df_rna=df_rna,
                            output_dir=args.output_dir, logger=logger)

    # Network matrices with labels: W (site × kinase), the TF matrix (target × TF), the kinase drive knots.
    site_labels_arr = np.array([f"{p}_{s}" for i, p in enumerate(idx.proteins) for s in idx.sites[i]])
    w_coo = W_global.tocoo()
    pd.DataFrame({"Site": site_labels_arr[w_coo.row], "Kinase": np.array(idx.kinases)[w_coo.col],
                  "Weight": w_coo.data}).to_csv(os.path.join(args.output_dir, "network_W_global.csv"), index=False)
    tf_coo = tf_mat.tocoo()
    protein_labels_arr = np.array(idx.proteins)
    pd.DataFrame({"Target": protein_labels_arr[tf_coo.row], "Source_TF": protein_labels_arr[tf_coo.col],
                  "Weight": tf_coo.data}).to_csv(os.path.join(args.output_dir, "network_tf_mat.csv"), index=False)
    pd.DataFrame(kin_in.Kmat, index=idx.kinases, columns=[f"t_{t}" for t in kin_in.grid]).to_csv(
        os.path.join(args.output_dir, "network_kinase_inputs.csv"))
    logger.info("[Output] Exporting network matrices with labels.")

    if args.use_initial_condition_from_data:
        _dump_y0(sys, args.output_dir)
        logger.info("[Model] Initial conditions set from data.")
    if sys.ic_policy != "data":
        logger.info("[Model] initial_condition_policy %s: the fit starts every solve at the steady state of its "
                    "parameters (tolerance %g).", sys.ic_policy, sys.steady_state_tol)

    # 5) Precompute loss data on solver time grid
    solver_times = np.unique(np.concatenate([args.time_points_protein, args.time_points_rna, args.time_points_phospho]))

    loss_data = prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, solver_times)
    from networkmodel.baselines import baseline_index  # baseline times defined once (N7)

    loss_data["prot_base_idx"] = baseline_index(solver_times, "protein", sys.baseline_times)
    loss_data["rna_base_idx"] = baseline_index(solver_times, "rna", sys.baseline_times)
    loss_data["pho_base_idx"] = baseline_index(solver_times, "phospho", sys.baseline_times)
    args.baseline_times = dict(sys.baseline_times)  # recorded in effective_settings (rebuilds read the run's own)
    if str(getattr(args, "observable_scaling", "fold_change")) != "fold_change":  # T1.3
        loss_data["observable_scaling"] = str(args.observable_scaling)
        sys.observable_data = (loss_data, solver_times)  # the exports compute the same scales
        logger.info("[Observables] %s: scales are computed in closed form at every evaluation.",
                    args.observable_scaling)
    logger.info(
        "[GlobalObjective] Loss data mapped with %s state layout; phospho rows=%d; lambda_phospho=%g",
        loss_data.get("state_layout", "standard"),
        int(loss_data.get("n_ph", 0)),
        float(args.lambda_phospho),
    )
    if float(args.lambda_phospho) == 0.0 and int(loss_data.get("n_ph", 0)) > 0:
        logger.warning("[GlobalObjective] Phospho data are present but --lambda-phospho is zero.")

    # 6) Decision vector bounds

    # Calculate optimal bounds based on network topology and data constraints
    custom_bounds = calculate_bio_bounds(
        idx, df_prot, df_rna, tf_mat, kin_in,
        time_points={"protein": args.time_points_protein, "rna": args.time_points_rna,
                     "phospho": args.time_points_phospho})

    # Initialize raw params using these custom bounds for optimization.
    # The theta layout intentionally excludes network alpha/beta construction weights.
    theta0, slices, xl, xu = init_raw_params(defaults, custom_bounds=custom_bounds)

    # N24 (P3 decision 4): parameters without data influence are fixed at their start value and reported.
    from networkmodel.utils import (WEIGHT_SET_NOTE, ZERO_INFLUENCE_LABEL, apply_zero_influence_mask,
                                    zero_influence_parameters)

    _st = getattr(sys, "smoothing_targets", None)  # fitted λ: an edge counts if it has weight at λ = 0 or λ = 1
    _zi = zero_influence_parameters(idx, W_global if _st is None else (abs(_st["W0"]) + abs(_st["W1"])),
                                    tf_mat if _st is None else (abs(_st["TF0"]) + abs(_st["TF1"])),
                                    edge_kinases=set(df_kin["kinase"]))
    if tf_info["driven"]:
        _zi["data_driven"] = sorted(tf_info["driven"])
    _xl_design, _xu_design = np.array(xl, dtype=float, copy=True), np.array(xu, dtype=float, copy=True)
    xl, xu, zero_influence_mask, _zi_names = apply_zero_influence_mask(_zi, idx, slices, theta0, xl, xu)
    for _n in _zi_names:
        _why = (f"all edge weights <= {_zi['threshold']:g}" if _n.startswith("c_k[")
                else "protein without phosphosites; E_i acts only on site states")
        if _n.startswith("c_k[") and _n[4:-1] in _zi["c_k_weight_set"]:
            _why += f"; {WEIGHT_SET_NOTE}"
        logger.warning("[Identifiability] %s: %s (%s; fixed at its start value).", _n, ZERO_INFLUENCE_LABEL, _why)
    for _s in _zi["sites_without_kinase_inflow"]:
        logger.warning("[Identifiability] site %s has no kinase inflow (all edge weights <= %g); its Dp_i only sets "
                       "the decay of its initial value (N24).", _s, _zi["threshold"])
    from common.results import update_metadata as _upd_meta

    _upd_meta(args.output_dir, {"zero_influence": {
        "threshold": _zi["threshold"], "rule": "c_k: |W| <= threshold * max(1, max|W|) counts as no edge and no TF output "
                                          "via the driver map; E_i: protein without phosphosites",
        "label": ZERO_INFLUENCE_LABEL, "fixed_parameters": _zi_names,
        "set_by_kinopt_weight": [f"c_k[{k}]" for k in _zi["c_k_weight_set"]], "set_by_kinopt_weight_note": WEIGHT_SET_NOTE,
        "sites_without_kinase_inflow": _zi["sites_without_kinase_inflow"]}})

    pinn_config = None
    pinn_spec = None

    if args.enable_pinn:
        # Quarantined (KNOWN_ISSUES N12): no PINN/NeuralODE in mechanistic experiments; it can mask solver
        # failures. The code is kept under experimental/ and is not reachable from this workflow.
        raise ValueError(
            "enable_pinn is not available in the networkmodel workflow: the PINN/NeuralODE path is quarantined "
            "under experimental/ (see KNOWN_ISSUES.md N12). Set enable_pinn = false."
        )
        from experimental.pinn import PinnConfig, extend_theta_with_pinn

        pinn_config = PinnConfig.from_args(args)
        theta0, xl, xu, pinn_spec = extend_theta_with_pinn(
            theta0=theta0,
            xl=xl,
            xu=xu,
            sys=sys,
            config=pinn_config,
        )

        logger.info(
            "[PINN] Enabled mode=%s hidden_size=%d depth=%d neural_params=%d total_theta=%d",
            pinn_config.mode,
            pinn_config.hidden_size,
            pinn_config.depth,
            pinn_spec.n_neural_params,
            theta0.size,
        )
    else:
        from types import SimpleNamespace

        # Mechanistic run: a plain "off" record; the PINN package is not imported (N12).
        pinn_config = SimpleNamespace(enabled=False, mode="off")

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

    if pinn_spec is not None and getattr(pinn_spec, "n_neural_params", 0):
        parameter_names[pinn_spec.nn_slice] = list(pinn_spec.parameter_names)

    parameter_names = parameter_names.tolist()

    _record_effective_settings(args, custom_bounds, slices, xl, xu, weight_cfg)

    logger.info("[Optimizer] theta0.shape=%s xl.shape=%s xu.shape=%s", theta0.shape, xl.shape, xu.shape)
    if theta0.shape != xl.shape or theta0.shape != xu.shape:
        raise ValueError(f"theta0/xl/xu shape mismatch: {theta0.shape}, {xl.shape}, {xu.shape}")
    if "alpha" in slices or "beta" in slices:
        raise ValueError("alpha/beta are fixed network weights and must not be optimized")
    for _name, _sl in slices.items():
        logger.info("[Optimizer] theta group %-8s slice=(%d,%d) size=%d", _name, _sl.start, _sl.stop,
                    _sl.stop - _sl.start)

    opt_proteins, opt_sites, opt_kinases = get_optimized_sets(idx, slices, xl, xu)

    logger.info(f"[Optimized] Proteins with free vars: {len(opt_proteins)} / {idx.N}")
    logger.info(f"[Optimized] Sites with free Dp_i:  {len(opt_sites)} / {idx.total_sites}")
    logger.info(f"[Optimized] Kinases with free c_k: {len(opt_kinases)} / {len(idx.kinases)}")

    with open(os.path.join(args.output_dir, "optimized_entities.json"), "w") as f:
        json.dump(
            {
                "proteins": sorted(opt_proteins),
                "sites": sorted(opt_sites),
                "kinases": sorted(opt_kinases),
            },
            f,
            indent=2,
        )

    # --- HYPERPARAMETER SCAN ---
    if args.scan:

        runner = None
        pool = None
        logger.warning(
            "[Deprecated Config] Hyperparameter scan is retained for compatibility but runs without legacy evolutionary parallelization in JAXopt mode.")

        # This function will run the loop, save Excel/PNGs, and return the best dict
        best_lambdas = run_hyperparameter_scan(
            args, sys, loss_data, defaults, solver_times, runner, slices, xl, xu
        )

        logger.info(f"[Runner] Adopting optimized hyperparameters: {best_lambdas}")
        lambdas = {
            "protein": best_lambdas["lambda_protein"],
            "phospho": best_lambdas["lambda_phospho"],
            "rna": best_lambdas["lambda_rna"],
            "prior": best_lambdas["lambda_prior"]
        }

        if pool is not None:
            pool.close()
            pool.join()

    else:
        # Standard manual arguments
        lambdas = {
            "protein": args.lambda_protein,
            "rna": args.lambda_rna,
            "phospho": args.lambda_phospho,
            "prior": args.lambda_prior
        }

    logger.info(f"[Scan] Using lambdas: {lambdas}")

    warn_deprecated_backend_options(vars(args), logger_obj=logger)
    args.solver = "jaxopt"
    mode = detect_data_mode(loss_data=loss_data, logger_obj=logger)
    # PRIOR-A: the objective prior from the priors file, resolved per parameter against the design bounds.
    from networkmodel.priors import load_spec as _load_prior_spec, resolve as _resolve_prior, resolve_prior_path
    from networkmodel.priors import noise_var_from_pilot as _noise_var_from_pilot
    from networkmodel.priors import pseudo_observation_weight as _pseudo_obs_weight
    from networkmodel.priors import resolve_noise_var as _resolve_noise_var

    _prior_path = resolve_prior_path(getattr(args, "prior_file", ""), getattr(args, "resolved_config_path", None))
    from networkmodel import parameterisation as _param

    _sp_np = lambda _x: _param.to_physical_np(_x, "logaddexp")  # noqa: E731  raw -> physical (T1.1-aware)
    from networkmodel.priors import with_ck_centre as _with_ck_centre

    _prior_spec = _with_ck_centre(_load_prior_spec(_prior_path), str(getattr(args, "ck_prior_centre", "kinopt_beta")))
    # PRIOR-B: one pseudo-observation weighs what one data point weighs (kappa_1 = mean_m noise_var_m / N_m).
    _n_obs = {"protein": int(np.sum(loss_data.get("w_prot", []))) if mode.fit_protein else 0,
              "mrna": int(np.sum(loss_data.get("w_rna", []))) if mode.fit_mrna else 0,
              "phospho": int(np.sum(loss_data.get("w_pho", []))) if mode.fit_phospho else 0}
    _lam = {"protein": float(lambdas["protein"]), "mrna": float(lambdas["rna"]), "phospho": float(lambdas["phospho"])}
    _pow, _calib = None, {}
    if (_prior_spec.get("global") or {}).get("strength") == "pseudo_observation":
        # DECISIONS_S2 item 2: noise_var rule (design_delta default | pilot | table); kappa_1 includes lambda_m.
        _nv = _resolve_noise_var(_prior_spec)
        _nv_values, _pilot = _nv["values"], None
        if _nv["rule"] == "pilot":
            # One prior-off fit, warm-started from the first multistart start (theta0 projected on the box).
            from networkmodel.optimizers import minimize_bounded as _mb
            from networkmodel.utils import n_eff_per_modality as _n_eff_m

            _pp = GlobalODEScalarObjective(prior=None, sys=sys, slices=slices, loss_data=loss_data, defaults=defaults,
                                           lambdas=lambdas, time_grid=solver_times, xl=xl, xu=xu, data_mode=mode,
                                           pinn_config=pinn_config, pinn_spec=pinn_spec, optimizer=args.optimizer)
            _pres = _mb(_pp.objective, theta0, xl, xu, optimizer="lbfgsb")
            _, _pbrk = _pp._objective_raw(np.asarray(_pres.theta, dtype=float))
            _loss = {m: float(_pbrk[m]) for m in ("protein", "mrna", "phospho") if m in _pbrk}
            _wsum = {"protein": float(np.sum(loss_data.get("w_prot", []))),
                     "mrna": float(np.sum(loss_data.get("w_rna", []))),
                     "phospho": float(np.sum(loss_data.get("w_pho", [])))}
            _neff = _n_eff_m(loss_data, mode, {"protein": _lam["protein"], "rna": _lam["mrna"],
                                               "phospho": _lam["phospho"]})
            _nv_values = _noise_var_from_pilot(_loss, _wsum, _neff)
            if not _nv_values or not all(v > 0.0 for v in _nv_values.values()):  # review N2
                raise RuntimeError(f"noise_var = 'pilot': non-positive or empty sigma²-hat {_nv_values}; use "
                                   "'design_delta' or a table")
            if _pres.status != "converged":
                logger.warning("[Prior] pilot prior-off fit ended %s (KKT %.3g): sigma²-hat from a stalled fit",
                               _pres.status, _pres.kkt_residual)
            _pilot = {"status": _pres.status, "kkt_residual": float(_pres.kkt_residual),
                      "objective": float(_pres.final_objective), "loss_terms": _loss, "n_eff": _neff}
            logger.info("[Prior] pilot prior-off fit: %s, objective %.8g; noise_var %s", _pres.status,
                        _pres.final_objective, _nv_values)
        _pow = _pseudo_obs_weight(_nv_values, _n_obs, _lam)
        _calib = {"noise_var_rule": _nv["rule"], "noise_var": _nv_values, "delta": _nv["delta"],
                  "n_obs": _n_obs, "lambdas": _lam, "kappa_1": _pow, "pilot": _pilot}
    nm_prior = _resolve_prior(_prior_spec, parameter_names, _sp_np(_xl_design), _sp_np(_xu_design),
                              fixed=zero_influence_mask, kinopt_beta=kin_beta_map,
                              regularization_lambda=float(lambdas["prior"]), pseudo_observation_weight=_pow,
                              spec_path=_prior_path, calibration=_calib)
    if nm_prior.n_hyper:
        # c_k pooling fixed_tau: the fitted hyperparameter exp(mu) goes on the tail of θ, softplus coordinate.
        _isp = _param.to_raw_np
        _hl, _hu = nm_prior.hyper_bounds()
        theta0 = np.concatenate([np.asarray(theta0, float), _isp(nm_prior.hyper_init())])
        xl = np.concatenate([np.asarray(xl, float), _isp(_hl)])
        xu = np.concatenate([np.asarray(xu, float), _isp(_hu)])
        zero_influence_mask = np.concatenate([np.asarray(zero_influence_mask, bool), np.zeros(nm_prior.n_hyper, bool)])
        parameter_names = list(parameter_names) + [h["parameter"] for h in nm_prior.hyper_rows]
    _prior_sha = nm_prior.to_csv(os.path.join(args.output_dir, "priors_resolved.csv"))
    _upd_meta(args.output_dir, {"priors": {**nm_prior.metadata(_prior_sha), "n_obs": _n_obs,
                                           "pseudo_observation_weight": _pow,
                                           "ck_prior_centre": str(getattr(args, "ck_prior_centre", "kinopt_beta"))}})
    logger.info("[Prior] %s: mode %s, strength %g, aggregation %s, %d parameters + %d hyperparameters "
                "(priors_resolved.csv); design-middle c_k centres: %s", _prior_path, nm_prior.mode,
                nm_prior.strength, nm_prior.aggregation, nm_prior.n, nm_prior.n_hyper,
                ", ".join(nm_prior.fallback_entities()) or "none")
    def _make_problem(_prior):
        """The run's ``GlobalODEScalarObjective`` with the given prior."""
        return GlobalODEScalarObjective(
            prior=_prior,
            sys=sys,
            slices=slices,
            loss_data=loss_data,
            defaults=defaults,
            lambdas=lambdas,
            time_grid=solver_times,
            xl=xl,
            xu=xu,
            data_mode=mode,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
            optimizer=args.optimizer,
        )

    problem = _make_problem(nm_prior)

    def _is_pinn_runtime() -> bool:
        """True when an enabled hybrid/neuralode PINN with neural parameters is in use."""
        return (
                pinn_config is not None
                and getattr(pinn_config, "enabled", False)
                and str(getattr(pinn_config, "mode", "off")).lower() in {"hybrid", "neuralode"}
                and pinn_spec is not None
                and getattr(pinn_spec, "n_neural_params", 0) > 0
        )

    def _simulate_current(theta):
        """Measured output tables at the current parameters (PINN simulation when in use)."""
        if _is_pinn_runtime():
            return simulate_pinn_and_measure(
                sys=sys,
                idx=idx,
                theta=theta,
                slices=slices,
                pinn_config=pinn_config,
                pinn_spec=pinn_spec,
                t_points_p=args.time_points_protein,
                t_points_r=args.time_points_rna,
                t_points_pho=args.time_points_phospho,
            )

        return simulate_and_measure(
            sys,
            idx,
            args.time_points_protein,
            args.time_points_rna,
            args.time_points_phospho,
        )

    n_protein_obs = int(loss_data.get("n_p", 0))
    n_rna_obs = int(loss_data.get("n_r", 0))
    n_phospho_obs = int(loss_data.get("n_ph", 0))
    n_total_obs = n_protein_obs + n_rna_obs + n_phospho_obs

    n_protein_entities = int(df_prot["protein"].nunique()) if "protein" in df_prot.columns else 0
    n_rna_entities = int(df_rna["protein"].nunique()) if "protein" in df_rna.columns else 0

    if {"protein", "psite"}.issubset(df_pho.columns):
        n_phospho_sites = int(df_pho[["protein", "psite"]].drop_duplicates().shape[0])
    elif "psite" in df_pho.columns:
        n_phospho_sites = int(df_pho["psite"].nunique())
    else:
        n_phospho_sites = 0

    n_protein_times = int(df_prot["time"].nunique()) if "time" in df_prot.columns else 0
    n_rna_times = int(df_rna["time"].nunique()) if "time" in df_rna.columns else 0
    n_phospho_times = int(df_pho["time"].nunique()) if "time" in df_pho.columns else 0

    logger.info(
        "[Data] Loss observations: "
        "%d protein rows, %d RNA rows, %d phospho rows | Total %d observation rows",
        n_protein_obs,
        n_rna_obs,
        n_phospho_obs,
        n_total_obs,
    )

    logger.info(
        "[Data] Loss entities: "
        "%d protein entities × %d time points, "
        "%d RNA entities × %d time points, "
        "%d phosphosites × %d time points",
        n_protein_entities,
        n_protein_times,
        n_rna_entities,
        n_rna_times,
        n_phospho_sites,
        n_phospho_times,
    )

    configure_jax_parallelism(max_workers=args.cores, logger_obj=logger)

    theta_start = theta0  # first start of the fit
    _pooled_start = bool(nm_prior.pools("empirical_bayes"))
    if nm_prior.pools("empirical_bayes"):  # POOLING_GENERAL: mu, tau from the outer loop, then the usual fit
        nm_prior, theta_start = _empirical_bayes_pooling(args, nm_prior, _make_problem, theta0, xl, xu,
                                                         zero_influence_mask, mode, parameter_names)
        problem = _make_problem(nm_prior)
        _prior_sha = nm_prior.to_csv(os.path.join(args.output_dir, "priors_resolved.csv"))
        _upd_meta(args.output_dir, {"priors": {**nm_prior.metadata(_prior_sha), "n_obs": _n_obs,
                                               "pseudo_observation_weight": _pow}})

    ctx = InferenceContext(
        objective_fun=problem.objective,
        theta0=theta_start,
        lower=xl,
        upper=xu,
        mode=mode,
        output_dir=args.output_dir,
        parameter_names=parameter_names,
        maxiter=args.max_iter,
        tol=1e-6,
        optimizer=args.optimizer,
    )
    _ms_solutions = None  # DECISIONS_C1_FINAL item 2: kept multistart solutions for the profile reference
    if args.n_starts > 1:
        # P4: a failed multistart is an error (no single-start fallback); _run_fit_multistart records it.
        _parallel = str(getattr(args, "multistart_parallel", "threads"))
        _payload = None
        if _parallel == "processes" and int(args.cores) > 1:  # A4: workers rebuild the objective from the payload
            _payload = write_posterior_payload(ctx=ctx, runner_args=args, lambdas=lambdas,
                                               output_dir=args.output_dir)
        ms = _run_fit_multistart(ctx, args, payload=_payload, pooled_start=_pooled_start)
        best_row = ms["best"].drop(
            columns=["start_id", "seed", "success", "selected_best"],
            errors="ignore",
        ).iloc[0]
        best_x = np.asarray(best_row.values, dtype=np.float64)
        best_f = float(ms["summary"].loc[ms["summary"]["selected_best"], "final_objective"].iloc[0])
        # DECISIONS_C1_FINAL item 2: the best kept multistart solutions (up to 5, by objective) seed the
        # data-only profile reference.
        _ok = ms["summary"][ms["summary"]["success"].astype(bool)].sort_values("final_objective")
        _pars = ms["parameters"].set_index("start_id").drop(columns=["seed", "success", "selected_best"],
                                                             errors="ignore")
        _ms_solutions = np.asarray([_pars.loc[int(_sid)].to_numpy(dtype=np.float64)[: best_x.size]
                                    for _sid in _ok["start_id"].head(5)], dtype=np.float64)
        opt_state = None
        # Repopulate problem.final_loss_breakdown from the winning parameters.
        try:
            objective_raw = getattr(problem, "objective_raw", problem._objective_raw)
            _, breakdown = objective_raw(best_x)
            problem.final_loss_breakdown = {k: float(v) for k, v in breakdown.items()}
        except Exception as e:
            logger.warning("Could not repopulate loss breakdown after multistart: %s", e)
    else:
        best_x, opt_state, best_f = problem.solve(theta_start, maxiter=args.max_iter)

    # O01: the optimizer used, its stopping criteria and why it stopped (single-start fit).
    from common.results import update_metadata as _update_metadata

    _opt_res = getattr(problem, "last_optimizer_result", None)
    if _opt_res is not None:
        _update_metadata(args.output_dir, {"optimizer_result": _opt_res.summary()})
    # DECISIONS_C1 item 6: ODE solver steps and rejections at the fitted optimum (stiffness on larger networks).
    try:
        _sst = problem.solver_stats(best_x)
        _update_metadata(args.output_dir, {"solver_stats": {**_sst, "at": "fitted optimum (one solve on the fit grid)"}})
        logger.info("[Solver] stats at the fitted optimum: %s", _sst)
    except Exception:
        logger.exception("[Solver] solver statistics at the fitted optimum could not be computed.")

    res = JaxoptResult(
        X=np.asarray([best_x], dtype=float),
        F=np.asarray([[best_f]], dtype=float),
        objective_value=float(best_f),
        params=np.asarray(best_x, dtype=float),
        state=opt_state,
        data_mode=mode,
        loss_breakdown=dict(problem.final_loss_breakdown),
    )
    # Replace the original ctx with a post-optimization version.
    # Only theta0 changes — everything else is identical.
    ctx = InferenceContext(
        objective_fun=problem.objective,
        theta0=best_x,
        lower=xl,
        upper=xu,
        mode=mode,
        output_dir=args.output_dir,
        parameter_names=parameter_names,
        maxiter=args.max_iter,
        tol=1e-6,
        optimizer=args.optimizer,
    )

    # Final phase: every run keeps its rebuild payload (θ̂, the raw box incl. masks, names, inputs), so later analyses
    # (milestone profiles, experiment design T1.6, posterior, PEtab export) can rebuild its objective.
    _run_payload = write_posterior_payload(ctx=ctx, runner_args=args, lambdas=lambdas, output_dir=args.output_dir)
    logger.info("[Output] Rebuild payload: %s", _run_payload)

    profile_summary = None  # pre-merge item 5: profile results feed the identifiability labels
    profile_reference = None  # DECISIONS_C1 item 1: data-only reference optimum and threshold
    profile_refinement = None  # DECISIONS_C1_REFINE A: reference refinement rounds
    if args.profile_likelihood and args.profile_indices.strip():
        try:
            logger.info("[Profile] Profile likelihood requested for indices: %s", args.profile_indices)

            profile_indices = [int(x) for x in args.profile_indices.split(",") if x.strip()]

            profile_run_config_path = write_posterior_payload(
                ctx=ctx,
                runner_args=args,
                lambdas=lambdas,
                output_dir=args.output_dir,
            )
            if _ms_solutions is not None and len(_ms_solutions):
                from networkmodel.ProfileWorker import REFERENCE_STARTS_FILE

                np.save(Path(profile_run_config_path).parent / REFERENCE_STARTS_FILE, _ms_solutions)

            profile_result = run_profile_likelihood_standalone_processes(
                run_config_path=profile_run_config_path,
                output_dir=args.output_dir,
                parameter_indices=profile_indices,
                grid_size=args.profile_grid_size,
                max_workers=int(os.environ.get("PHOSKINTIME_PROFILE_WORKERS", "1")),  # parallel profile workers (default 1)
            )

            logger.info(
                "[Profile] Profile likelihood complete | rows=%d | output_dir=%s",
                len(profile_result["summary"]),
                profile_result["output_dir"],
            )
            profile_summary = profile_result["summary"]
            profile_reference = profile_result.get("reference")
            profile_refinement = profile_result.get("refinement")

        except Exception:
            logger.exception("[Profile] Profile likelihood failed.")

    if args.posterior_sampling:  # LK-2 (checked at start: observation_model log_fc_gaussian)
        try:
            from networkmodel.bayes_run import run_posterior
            from networkmodel.options import noise_delta as _noise_delta

            logger.info("[Posterior] LK-2 NUTS: %d chains, warmup %d, samples %d, pooling %s.", args.bayes_chains,
                        args.posterior_num_warmup, args.posterior_num_samples, args.bayes_pooling)
            run_config_path = write_posterior_payload(ctx=ctx, runner_args=args, lambdas=lambdas,
                                                      output_dir=args.output_dir)
            _brk = dict(problem.final_loss_breakdown)
            posterior_result = run_posterior(
                run_config_path, Path(args.output_dir) / "posterior", chains=int(args.bayes_chains),
                warmup=int(args.posterior_num_warmup), samples=int(args.posterior_num_samples), seed=int(args.seed),
                pooling=str(args.bayes_pooling), tau_scale=float(args.bayes_tau_scale),
                sigma_prior_sd=float(args.bayes_sigma_prior_sd), noise_delta=_noise_delta(vars(args)),
                target_accept=float(args.bayes_target_accept), max_tree_depth=int(args.bayes_max_tree_depth),
                sigma_map={m: _brk[f"sigma_{m}"] for m in ("protein", "mrna", "phospho") if f"sigma_{m}" in _brk})
            _update_metadata(args.output_dir, {"posterior": posterior_result["diagnostics"]})
            logger.info("[Posterior] max R-hat %.4f, min ESS %.0f, divergences %s, clean %s",
                        posterior_result["diagnostics"]["max_rhat"], posterior_result["diagnostics"]["min_ess"],
                        posterior_result["diagnostics"]["divergences"], posterior_result["diagnostics"]["clean"])
        except Exception:
            logger.exception("[Posterior] Posterior sampling failed.")

    # Save full result object
    with open(os.path.join(args.output_dir, f"{args.solver}_optimization_result.pkl"), "wb") as f:
        pickle.dump(res, f)
    logger.info("[Output] Saved full optimization state (pickle).")

    logger.info("[Refinement] Scalar JAXopt mode uses deterministic local optimization; legacy refinement is not run.")

    # 10) Save scalar optimum with backward-compatible filenames
    X = res.X
    F = res.F

    np.save(os.path.join(args.output_dir, "pareto_X.npy"), X)
    np.save(os.path.join(args.output_dir, "pareto_F.npy"), F)

    # Also write CSV/JSON summaries with mode metadata.
    from networkmodel.optimizers import OPTIMIZER_LABELS

    output_paths = write_scalar_result_tables(args.output_dir, mode, F.reshape(-1),
                                              objective_backend=OPTIMIZER_LABELS[problem.optimizer])
    df_pareto = pd.read_csv(output_paths["legacy_objective"])
    logger.info(f"[Output] Saved scalar objective table: {len(df_pareto)} solution(s)")

    excel_path = os.path.join(args.output_dir, "pareto_front.xlsx")

    export_pareto_front_to_excel(
        res=res,
        sys=sys,
        idx=idx,
        slices=slices,
        output_path=excel_path,
        weights=(args.lambda_protein, args.lambda_rna, args.lambda_phospho),
        top_k_trajectories=None,
    )

    logger.info(f"[Output] Saved scalar objective Excel compatibility file: {excel_path}")

    # 11) Pick one solution
    # Modified solution selection using Fréchet distance
    F = res.F
    solution_breakdowns = []

    # Compute Fréchet distances for each solution
    frechet_scores = []
    for i in range(len(X)):
        theta = X[i].astype(float)

        if _is_pinn_runtime():
            # For hybrid, mechanistic parameters are used by the PINN RHS through theta.
            # For neuralode, they are inactive compatibility values.
            dfp_temp, dfr_temp, dfph_temp = _simulate_current(theta)
        else:
            params_temp = unpack_params(theta, slices)
            sys.update(**params_temp)
            dfp_temp, dfr_temp, dfph_temp = _simulate_current(theta)

        detailed_scores = {"prot": {}, "rna": {}, "phospho": {}}

        # Calculate Fréchet distance for each modality
        frechet_prot = 0.0
        frechet_rna = 0.0
        frechet_phospho = 0.0

        # Protein Fréchet distance
        if dfp_temp is not None and len(df_prot) > 0:
            for protein in df_prot['protein'].unique():
                obs = df_prot[df_prot['protein'] == protein][['time', 'fc']].values
                pred = dfp_temp[dfp_temp['protein'] == protein][['time', 'pred_fc']].values
                obs = obs[np.argsort(obs[:, 0])]
                pred = pred[np.argsort(pred[:, 0])]
                if len(obs) > 1 and len(pred) > 1:
                    d = frechet_distance(np.ascontiguousarray(obs), np.ascontiguousarray(pred))
                    frechet_prot += d
                    detailed_scores["prot"][protein] = d

        # RNA Fréchet distance
        if dfr_temp is not None and len(df_rna) > 0:
            for protein in df_rna['protein'].unique():
                obs = df_rna[df_rna['protein'] == protein][['time', 'fc']].values
                pred = dfr_temp[dfr_temp['protein'] == protein][['time', 'pred_fc']].values
                obs = obs[np.argsort(obs[:, 0])]
                pred = pred[np.argsort(pred[:, 0])]
                if len(obs) > 1 and len(pred) > 1:
                    d = frechet_distance(np.ascontiguousarray(obs), np.ascontiguousarray(pred))
                    frechet_rna += d
                    detailed_scores["rna"][protein] = d

        # Phospho Fréchet distance
        if dfph_temp is not None and len(df_pho) > 0:
            for site in df_pho['psite'].unique():
                obs = df_pho[df_pho['psite'] == site][['time', 'fc']].values
                pred = dfph_temp[dfph_temp['psite'] == site][['time', 'pred_fc']].values
                obs = obs[np.argsort(obs[:, 0])]
                pred = pred[np.argsort(pred[:, 0])]
                if len(obs) > 1 and len(pred) > 1:
                    d = frechet_distance(np.ascontiguousarray(obs), np.ascontiguousarray(pred))
                    frechet_phospho += d
                    detailed_scores["phospho"][site] = d

        # Weighted combination of Fréchet distances
        frechet_score = (args.lambda_protein * frechet_prot +
                         args.lambda_rna * frechet_rna +
                         args.lambda_phospho * frechet_phospho)
        frechet_scores.append(frechet_score)
        solution_breakdowns.append(detailed_scores)

    # Select solution with minimum Fréchet distance
    I = np.argmin(frechet_scores)

    best_breakdown = solution_breakdowns[I]

    logger.info("=" * 60)
    logger.info(f"FRECHET DISTANCE BREAKDOWN FOR BEST SOLUTION (Index {I})")
    logger.info("=" * 60)
    logger.info(f"{'Modality':<10} | {'Protein/Site':<20} | {'Fréchet Dist':<12}")
    logger.info("-" * 60)

    for modality, scores in best_breakdown.items():
        # Sort by worst fit first to spot "ballooning" or "flat" issues
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for name, val in sorted_items:
            logger.info(f"{modality:<10} | {name:<20} | {val:>12.6f}")

    logger.info("-" * 60)
    logger.info(f"TOTAL WEIGHTED FRECHET SCORE: {frechet_scores[I]:.6f}")
    logger.info("=" * 60)

    theta_best = X[I].astype(float)
    if nm_prior.n_hyper:
        _upd_meta(args.output_dir, {"priors_fitted_hyperparameters": {
            h["parameter"]: float(_param.to_physical_np(theta_best[len(theta_best) - nm_prior.n_hyper + j],
                                                        "logaddexp"))
            for j, h in enumerate(nm_prior.hyper_rows)}})
    params = unpack_params(theta_best[: max(sl.stop for sl in slices.values())], slices)

    is_pinn_runtime = (
            pinn_config is not None
            and getattr(pinn_config, "enabled", False)
            and str(getattr(pinn_config, "mode", "off")).lower() in {"hybrid", "neuralode"}
            and pinn_spec is not None
            and getattr(pinn_spec, "n_neural_params", 0) > 0
    )

    if is_pinn_runtime:
        from experimental.pinn.diagnostics import (
            write_pinn_parameter_reports,
            write_pinn_rhs_reports,
        )

        pinn_times = np.unique(
            np.concatenate(
                [
                    args.time_points_protein,
                    args.time_points_rna,
                    args.time_points_phospho,
                ]
            ).astype(np.float64)
        )

        pinn_Y = simulate_pinn_diffrax(
            sys=sys,
            theta=theta_best,
            slices=slices,
            pinn_config=pinn_config,
            pinn_spec=pinn_spec,
            t_eval=pinn_times,
            rtol=1e-5,
            atol=1e-7,
            max_steps=5000,
        )

        write_pinn_parameter_reports(
            theta=theta_best,
            theta0=theta0,
            lower=xl,
            upper=xu,
            spec=pinn_spec,
            output_dir=args.output_dir,
            logger=logger,
        )

        write_pinn_rhs_reports(
            theta=theta_best,
            spec=pinn_spec,
            pinn_config=pinn_config,
            idx=idx,
            time_grid=pinn_times,
            trajectory=pinn_Y,
            output_dir=args.output_dir,
            logger=logger,
            model_code=args.model_code,
            jacobian_stride=1,
            max_jacobian_timepoints=25,
        )

    if not _is_pinn_runtime() or str(pinn_config.mode).lower() == "hybrid":
        sys.update(**params)

    if getattr(sys, "ic_policy", "data") == "steady_state_all":
        _record_pre_equilibration(args.output_dir, sys, idx)
    if getattr(sys, "observable_data", None) is not None:
        _record_observable_scales(args.output_dir, sys, idx)

    if args.sensitivity:
        run_sensitivity_analysis(
            sys=sys,
            idx=idx,
            fitted_params=params,
            output_dir=args.output_dir,
            metric=args.sensitivity_metric,
            seed=args.seed,
        )

    # 1. Export Dynamic Kinase Activities (Mechanism check)
    export_kinase_activities(sys, idx, args.output_dir)
    logger.info("[Output] Saved dynamic kinase activities.")
    from networkmodel.export import export_dense_diagnostics
    export_dense_diagnostics(sys, idx, args.output_dir)

    # 2. Export Parameter Correlations (Identifiability check)
    export_param_correlations(res, slices, idx, args.output_dir, best_idx=I)
    logger.info("[Output] Saved parameter correlation analysis.")

    # 3. Residuals (Check for systematic bias in best solution)
    export_residuals(sys, idx, df_prot, df_rna, df_pho, args.output_dir)
    logger.info("[Output] Saved residual analysis.")

    # 4. Parameter Uncertainty (Check robustness around scalar optimum)
    export_parameter_distributions(res, slices, idx, args.output_dir)
    logger.info("[Output] Saved parameter uncertainty analysis.")

    logger.info("[Model] System updated with optimized parameters.")
    logger.info(f"[Selection] Best solution index: {I}, Fréchet score: {frechet_scores[I]:.6f}")

    # Save the phosphorylation rates
    export_S_rates(sys, idx, args.output_dir, filename="S_rates_picked.csv", long=True)
    logger.info("[Output] Saved phosphorylation rates for picked solution.")

    plot_s_rates_report(
        f"{args.output_dir}/S_rates_picked.csv",
        f"{args.output_dir}/S_rates_report.pdf",
        top_k_sites_per_protein=24,
        max_sites_per_page=12,
        ncols=3,
        normalize_per_site=False,
        heatmap_per_protein=True,
        heatmap_cap_sites=80,
    )

    logger.info(
        f"[Output] Saved phosphorylation rates report for picked solution {args.output_dir}/S_rates_report.pdf.")

    # 12) Export picked solution
    dfp, dfr, dfph = _simulate_current(theta_best)

    # Save raw preds
    if dfp is not None: dfp.to_csv(os.path.join(args.output_dir, "pred_prot_picked.csv"), index=False)
    if dfr is not None: dfr.to_csv(os.path.join(args.output_dir, "pred_rna_picked.csv"), index=False)
    if dfph is not None: dfph.to_csv(os.path.join(args.output_dir, "pred_phospho_picked.csv"), index=False)

    p_out = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in params.items()}
    with open(os.path.join(args.output_dir, "fitted_params_picked.json"), "w") as f:
        json.dump(p_out, f, indent=2)

    # N22 (P3 decision 5): parameters at a sampling-design bound are labelled, not reported as point estimates.
    from networkmodel.utils import design_rate_bounds, parameter_status

    _design_info = design_rate_bounds({"protein": args.time_points_protein, "rna": args.time_points_rna,
                                       "phospho": args.time_points_phospho})
    # Pre-merge item 5: identifiability from profile likelihoods when they were run, else "not assessed".
    from networkmodel.utils import PROFILE_RULE, identifiability_from_profile

    _ident, _ident_meta, _profile_info, _fit_gap = {}, {"profiles_run": False}, {}, None
    if profile_summary is not None and len(profile_summary) and profile_reference is not None:
        # DECISIONS_C1 items 1-2: data-only profiles, labels against the data-only reference.
        _f_ref, _thr = float(profile_reference["f_ref"]), float(profile_reference["threshold"])
        _details, _better = {}, []
        _ref_status = str(profile_reference.get("status", ""))
        _th_ref = np.asarray(profile_reference.get("theta_ref", theta_best), dtype=float)
        from networkmodel import parameterisation as _param2

        _sp = lambda _x: _param2.to_physical_np(_x, "logaddexp")  # noqa: E731  raw -> physical (T1.1-aware)
        # DECISIONS_C1_FINAL item 3: data-only value of every parameter; interval for the profiled ones.
        if profile_reference.get("usable", profile_reference.get("converged", False)):
            _profile_info = {_n: {"value_data_only": float(_sp(_th_ref[_k]))} for _k, _n in enumerate(parameter_names)}
        for _pname, _pdf in profile_summary.groupby("parameter_name"):
            _j = list(parameter_names).index(_pname)
            _r = identifiability_from_profile(_pdf, f_ref=_f_ref, threshold=_thr, reference_status=_ref_status,
                                              center_physical=float(_sp(_th_ref[_j])),
                                              bounds_physical=(float(_sp(xl[_j])), float(_sp(xu[_j]))))
            _ident[_pname] = _r["label"]
            _details[_pname] = {"sides": _r["sides"], "n_usable": _r["n_usable"], "n_converged": _r["n_converged"],
                                "approximate": _r["approximate"], "interval": list(_r["interval"])}
            if _pname in _profile_info:
                _profile_info[_pname].update(lower=_r["interval"][0], upper=_r["interval"][1])
            _better += _r["better_points"]
        # DECISIONS_C1_REFINE A: parameters whose profiles still beat the reference after the last round.
        from networkmodel.utils import UNSTABLE_REFERENCE_LABEL

        for _pname in (profile_refinement or {}).get("unstable_parameters", []):
            if _pname in _ident:
                _ident[_pname] = UNSTABLE_REFERENCE_LABEL
                if _pname in _profile_info:
                    _profile_info[_pname].update(lower=float("nan"), upper=float("nan"))
        for _bp in _better:
            logger.warning("[Identifiability] profile point beats the data-only reference: %s = %.6g (side %s), "
                           "objective %.10g, delta %.3g (not refitted)", _bp["parameter"],
                           _bp["grid_value_physical"], _bp["side"], _bp["objective"], _bp["delta"])
        # Review m3: the worker rebuilds the objective; its data-only value at theta-hat must equal the fit's data
        # terms (total - prior). A mismatch means the rebuild differs from the fit (then the labels are not trusted).
        _bd = getattr(res, "loss_breakdown", {}) or {}
        _data_fit = float(best_f) - float(_bd.get("prior", 0.0))
        _data_rebuild = float(profile_reference.get("f_at_theta_hat", float("nan")))
        _rebuild_ok = bool(np.isfinite(_data_rebuild) and abs(_data_rebuild - _data_fit) <= 1e-8 * max(1.0, abs(_data_fit)))
        if not _rebuild_ok:
            logger.warning("[Identifiability] profile rebuild mismatch: data terms at theta-hat %.12g (fit) vs %.12g "
                           "(rebuild); every label set to 'not assessed'", _data_fit, _data_rebuild)
            _ident = {k: "not assessed" for k in _ident}
            _profile_info = {}
        elif profile_reference.get("usable", profile_reference.get("converged", False)):
            _fit_gap = {"data_fit": _data_fit, "f_ref": _f_ref, "threshold": _thr}  # DECISIONS_S3 item 1
        _ident_meta = {"profiles_run": True, "threshold": _thr, "f_ref": _f_ref,
                       "reference_refinement": profile_refinement,
                       "rebuild_check": {"data_terms_fit": _data_fit, "data_terms_rebuild": _data_rebuild,
                                         "ok": _rebuild_ok, "tolerance": "1e-8 relative"},
                       "f_at_theta_hat_data_only": float(profile_reference.get("f_at_theta_hat", float("nan"))),
                       "reference_status": profile_reference.get("status"),
                       "reference_converged": bool(profile_reference.get("converged", False)),
                       "reference_usable": bool(profile_reference.get("usable", profile_reference.get("converged", False))),
                       "reference_start": profile_reference.get("reference_start"),
                       "reference_starts": profile_reference.get("starts"),
                       "n_eff": int(profile_reference.get("n_eff", 0)), "n_obs_incl_baseline": int(n_total_obs),
                       "rule": PROFILE_RULE + "; a side counts only with >= 2 converged refits (else 'not "
                               "assessed'); a side is bounded if a converged refit rises >= threshold above f_ref",
                       "labels": _ident, "sides": _details, "better_than_reference": _better}
    elif profile_summary is not None and len(profile_summary):
        _ident_meta = {"profiles_run": True, "error": "no data-only reference; every label 'not assessed'"}
    param_status = parameter_status(parameter_names, theta_best, xl, xu, slices, _design_info,
                                    fixed_names=_zi_names, identifiability=_ident, profile_info=_profile_info,
                                    fit_gap=_fit_gap,
                                    fixed_notes={f"c_k[{k}]": WEIGHT_SET_NOTE for k in _zi["c_k_weight_set"]})
    if _ident_meta.get("profiles_run"):
        _fi = param_status[param_status["fit_inside_interval"].notna()]
        _ident_meta["fit_inside_interval"] = {
            "rule": "exact: (data-only objective at theta-hat_fit - f_ref) <= threshold, one verdict for every "
                    "free parameter (a profile is a minimum over the other parameters); false -> status/label "
                    "'; fitted value set by the prior', not a point estimate (DECISIONS_S3 item 1; KNOWN_ISSUES N30)",
            "data_fit_minus_f_ref": (None if _fit_gap is None else _fit_gap["data_fit"] - _fit_gap["f_ref"]),
            "n_evaluated": int(len(_fi)), "n_false": int((_fi["fit_inside_interval"] == False).sum()),  # noqa: E712
            "false": [r.parameter for r in _fi.itertuples() if r.fit_inside_interval is False]}
    for _r in param_status.itertuples():
        if _r.status != "interior" or _r.identifiability != "not assessed":
            logger.warning("[Identifiability] %s = %.4g: %s", _r.parameter, _r.value, _r.label)
    logger.info("[Identifiability] labels: %s", param_status["label"].value_counts().to_dict())
    _upd_meta(args.output_dir, {"parameter_status": {
        "rule": f"within {100 * 0.01:g} % (physical) of a bound; design bounds: k_min = -ln(1-delta)/T, "
                "k_max = -ln(delta)/dt_min; interior parameters: profile label or 'not assessed'",
        "design": _design_info,
        "counts": param_status["status"].value_counts().to_dict(),
        "label_counts": param_status["label"].value_counts().to_dict(),
        "identifiability": _ident_meta,
        "point_estimates": [r.parameter for r in param_status.itertuples() if r.is_estimate],
        "not_point_estimates": {r.parameter: r.label for r in param_status.itertuples() if not r.is_estimate},
        "table": "parameter_status.csv"}})

    run_parameter_diagnostics(
        params=params,
        idx=idx,
        slices=slices,
        theta=theta_best,
        lower=xl,
        upper=xu,
        output_dir=args.output_dir,
        logger=logger,
    )

    run_trajectory_feature_export(
        df_prot_pred=dfp,
        df_rna_pred=dfr,
        df_pho_pred=dfph,
        df_prot_obs=df_prot,
        df_rna_obs=df_rna,
        df_pho_obs=df_pho,
        output_dir=args.output_dir,
        logger=logger,
    )

    # Write picked objective values. Global JAXopt now returns a scalar F with
    # per-modality components captured from the scalar objective breakdown.
    scalar_score = float(np.asarray(F[I]).reshape(-1)[0])
    picked = {"scalar_score": scalar_score}
    picked.update({k: float(v) for k, v in getattr(res, "loss_breakdown", {}).items()})
    with open(os.path.join(args.output_dir, "picked_objectives.json"), "w") as f:
        json.dump(picked, f, indent=2)

    logger.info("[Loss] Picked scalar objective breakdown: %s", picked)

    plot_goodness_of_fit(df_prot, dfp, df_rna, dfr, df_pho, dfph, output_dir=args.output_dir)
    logger.info("[Done] Goodness of Fit plot saved.")

    ts_dir = os.path.join(args.output_dir, "timeseries_plots")
    for g in idx.proteins:
        save_gene_timeseries_plots(
            gene=g,
            df_prot_obs=df_prot,
            df_prot_pred=dfp,
            df_rna_obs=df_rna,
            df_rna_pred=dfr,
            df_phos_obs=df_pho,
            df_phos_pred=dfph,
            output_dir=ts_dir,
            prot_times=args.time_points_protein,
            rna_times=args.time_points_rna,
            filename_prefix="fit"
        )

    logger.info("[Done] Time series plots saved.")

    logger.info("[Simulate] Running post-optimization dynamics check...")

    # 1. Simulate to see long-term behavior
    logger.info("[Simulate] Simulating system for 14 days to assess steady-state behavior.")
    t_check, Y_check = simulate_until_steady(
        sys,
        t_max=24 * 14 * 60,
        theta=theta_best,
        slices=slices,
        pinn_config=pinn_config,
        pinn_spec=pinn_spec,
    )

    # Log for each protein whether it approximately reached steady state (N11: Y_check is
    # (n_times, n_states); the check uses the protein's own states over the last 10 time points).
    for rep in steady_state_tail_report(Y_check, idx, window=10, tol=1e-4):
        logger.info(
            f"Protein {rep['protein']}: Steady state reached? {rep['reached']} "
            f"| final total protein={rep['final_total_protein']:.6g}, rel_tail_change={rep['rel_tail_change']:.3e}"
        )

    # 2. Plot every single protein
    plot_steady_state_all(
        t_check,
        Y_check,
        sys,
        idx,
        output_dir=args.output_dir,
        pinn_config=pinn_config,
    )

    logger.info("[Simulate] Check complete. Inspect 'steady_state_plots' folder.")

    if dfp is not None and dfr is not None and dfph is not None:
        export_results(sys, idx, df_prot, df_rna, df_pho, dfp, dfr, dfph, args.output_dir,
                       param_status=param_status)

    logger.info("[Done] Exported results saved.")

    # Display all parameters from the selected configuration class
    global_config = args.raw_config
    logger.info("=" * 80)
    logger.info("GLOBAL MODEL CONFIGURATION")
    logger.info("=" * 80)
    for key in dir(global_config):
        if not key.startswith('_'):  # Skip private/magic attributes
            value = getattr(global_config, key)
            logger.info(f"  {key:<40} = {value}")
    logger.info("=" * 80)

    # Display all parameters structured by type
    logger.info("=" * 80)
    logger.info("OPTIMIZED NETWORK PARAMETERS FOR PICKED SOLUTION")
    logger.info("=" * 80)

    # 1. Kinase Activities
    if 'c_k' in params:
        logger.info("Kinase Activities (c_k) [Fold-Change vs Prior]:")
        logger.info("-" * 80)
        for i, k_name in enumerate(sys.idx.kinases):
            val = params['c_k'][i]
            logger.info(f"  {k_name:<40} = {val:>12.6g}")

    # 2. Protein-Specific Rates
    rate_labels = {
        'A_i': 'Transcription Rates (A)',
        'B_i': 'RNA Degradation Rates (B)',
        'C_i': 'Translation Rates (C)',
        'D_i': 'Protein Degradation Rates (D, every state)',
        'E_i': 'Dephosphorylation Rates (E, one per protein, shared by its sites)'
    }

    for p_key, p_desc in rate_labels.items():
        if p_key in params:
            logger.info(f"{p_desc}:")
            logger.info("-" * 80)
            for i, p_name in enumerate(sys.idx.proteins):
                val = params[p_key][i]
                logger.info(f"  {p_name:<40} = {val:>12.6g}")

    # 3. Phosphatase Rates
    if 'Dp_i' in params:
        logger.info("Phospho-form Loss Rates (Dp, per site; does not return to the unphosphorylated pool):")
        logger.info("-" * 80)
        flat_idx = 0
        for i, p_name in enumerate(sys.idx.proteins):
            sites = sys.idx.sites[i]
            if not sites:
                continue
            for s_name in sites:
                val = params['Dp_i'][flat_idx]
                label = f"{p_name}_{s_name}"
                logger.info(f"  {label:<40} = {val:>12.6g}")
                flat_idx += 1

    # 4. Global Scalars
    if 'tf_scale' in params:
        logger.info("Global Parameters:")
        logger.info("-" * 80)
        val = float(params['tf_scale'])
        logger.info(f"  {'TF Saturation Scale':<40} = {val:>12.6g}")

    # The candidate selection (formerly only inside the dashboard pickle): Fréchet distance per candidate solution,
    # by layer (weighted by the lambdas into the total), the candidate's objective, and the selected one.
    _sel = pd.DataFrame({
        "candidate": np.arange(len(frechet_scores), dtype=int),
        "frechet_total": np.asarray(frechet_scores, dtype=float),
        **{f"frechet_{name}": [float(sum(b.get(key, {}).values())) for b in solution_breakdowns]
           for name, key in (("protein", "prot"), ("rna", "rna"), ("phospho", "phospho"))},
        "objective": np.asarray(F, dtype=float).reshape(len(frechet_scores), -1)[:, 0],
        "selected": np.arange(len(frechet_scores)) == int(I)})
    os.makedirs(os.path.join(args.output_dir, "optimization"), exist_ok=True)
    _sel.to_csv(os.path.join(args.output_dir, "optimization", "frechet_selection.csv"), index=False)
    logger.info("[Output] Saved candidate selection: optimization/frechet_selection.csv")

    if getattr(args, "export_fluxes", False) and not getattr(args, "export_time_resolved", False):
        logger.warning("[Output] --export-fluxes has no effect without --export-time-resolved.")
    if getattr(args, "export_time_resolved", False):
        # TIME_RESOLVED_EXPORT: the same code path as the standalone entry point (rebuild from this run's files).
        from networkmodel.time_resolved import export_time_resolved

        _tr = export_time_resolved(args.output_dir, export_fluxes=bool(getattr(args, "export_fluxes", False)))
        logger.info(f"[Output] Saved time-resolved export: {_tr}")

    # Finalize logging
    populate_standard_subdirs(args.output_dir)
    if getattr(args, "bundle", True):
        # The run bundle (contracts/phoskintime/1.0) for phoskintime-vis; a failure here never fails the run.
        try:
            from common.bundle import check_bundle, default_output, make_bundle

            _bundle = make_bundle(args.output_dir, default_output(args.output_dir, zip=True), zip=True)
            _check = check_bundle(_bundle)
            logger.info(f"[Bundle] Saved run bundle: {_bundle} ({'ok' if _check.ok else 'INVALID'})")
            for _e in _check.errors:
                logger.warning(f"[Bundle] {_e}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[Bundle] Run bundle not written: {exc}")
    logger.info(f"[Complete] All results saved to: {args.output_dir}")


if __name__ == "__main__":
    try:
        mp.set_start_method("fork", force=True)
    except Exception:
        pass
    main()
