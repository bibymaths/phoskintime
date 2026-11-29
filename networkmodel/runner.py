#! usr/bin/python

"""Run the command-line networkmodel workflow that loads data, builds topology, optimizes parameters, and writes outputs; it does not describe planned backends or execute unrelated optimization workflows on import, and it depends on networkmodel.analysis, networkmodel.buildmat, networkmodel.cache, networkmodel.config, networkmodel.dashboard_bundle, networkmodel.export, networkmodel.BayesianInference, networkmodel.io, networkmodel.jax_backend, networkmodel.mode_outputs, networkmodel.network, networkmodel.optproblem, networkmodel.params, networkmodel.scan, networkmodel.sensitivity, networkmodel.simulate, networkmodel.steadystate, networkmodel.utils."""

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
    """Handle internal close log handlers"""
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
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _default_config_path() -> Path:
    return DEFAULT_CONFIG_PATH


def parse_config_path(argv: list[str] | None = None) -> Path | None:
    """Parse only --conf so selected config is known before defaults are resolved."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--conf", default=None)
    known, _ = pre_parser.parse_known_args(argv)
    return Path(known.conf).expanduser() if known.conf else None


def _resolve_config_path(conf_path: Path | None) -> Path:
    return (conf_path or _default_config_path()).expanduser().resolve()


def load_networkmodel_config(conf_path: Path | None):
    """Load selected networkmodel config and expose it to networkmodel.config importers."""
    resolved = _resolve_config_path(conf_path)
    os.environ[NETWORKMODEL_CONFIG_ENV] = str(resolved)
    if "networkmodel.config" in sys.modules:
        importlib.reload(sys.modules["networkmodel.config"])
    from config_loader import load_config_toml

    return load_config_toml(resolved)


def _model_code(model: Any) -> int:
    if isinstance(model, int):
        return model
    name = str(model).strip().lower()
    mapping = {"distributive": 0, "sequential": 1, "successive": 1, "combinatorial": 2, "saturating": 4,
               "saturation": 4}
    return mapping.get(name, 4)


def _config_defaults(config: Any, resolved_config_path: Path, supplied_conf_path: Path | None) -> dict[str, Any]:
    default_path = _default_config_path().resolve()
    return {
        "conf": str(supplied_conf_path) if supplied_conf_path is not None else None,
        "resolved_config_path": str(resolved_config_path),
        "config_source": "custom" if supplied_conf_path is not None and resolved_config_path != default_path else "default",
        "kinase_net": config.kinase_net,
        "tf_net": config.tf_net,
        "ms": config.ms_data,
        "rna": config.rna_data,
        "phospho": config.phospho_data,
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
    """Build the full parser after config-backed defaults are known."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", default=config_defaults["conf"],
                        help="Path to TOML config used for networkmodel defaults.")
    parser.add_argument("--kinase-net", default=config_defaults["kinase_net"])
    parser.add_argument("--tf-net", default=config_defaults["tf_net"])
    parser.add_argument("--ms", default=config_defaults["ms"])
    parser.add_argument("--rna", default=config_defaults["rna"])
    parser.add_argument("--phospho", default=config_defaults["phospho"])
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
    parser.add_argument("--optimizer", type=str, choices=["projected_gradient", "lbfgsb"],
                        default=config_defaults["optimizer"],
                        help="Bounded optimizer of the fit (networkmodel.optimizers): projected_gradient (default, "
                             "jaxopt, maxiter = max_iter) or lbfgsb (scipy L-BFGS-B, stops on ftol/pgtol).")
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
    return parser


def resolve_runtime_config(args: argparse.Namespace, config_defaults: dict[str, Any]) -> argparse.Namespace:
    """Attach selected-config metadata and config-only defaults to parsed args."""
    for key, value in config_defaults.items():
        if key not in vars(args):
            setattr(args, key, value)
    return args


def parse_runtime_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse --conf first, load that config, then parse all args with selected defaults."""
    supplied_conf_path = parse_config_path(argv)
    resolved_config_path = _resolve_config_path(supplied_conf_path)
    config = load_networkmodel_config(supplied_conf_path)
    defaults = _config_defaults(config, resolved_config_path, supplied_conf_path)
    parser = build_parser(defaults)
    args = parser.parse_args(argv)
    return resolve_runtime_config(args, defaults), defaults


def _runtime_metadata_extra(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "supplied_config_path": args.conf,
        "resolved_config_path": args.resolved_config_path,
        "config_source": args.config_source,
        "effective_inputs": {
            "kinase_net": args.kinase_net,
            "tf_net": args.tf_net,
            "ms": args.ms,
            "rna": args.rna,
            "phospho": args.phospho,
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
    """Write the settings this run actually uses into metadata.json["effective_settings"] (META).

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
        "loss_function": "weighted mean squared error per modality (protein, RNA, phospho) + lambda_prior * prior "
                         "penalty (networkmodel.backend objective)",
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
        "baseline_times": {k: float(v) for k, v in __import__("networkmodel.baselines", fromlist=["x"]).BASELINE_TIMES.items()},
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
        "seeds": {"seed": int(args.seed), "pinn_seed": int(getattr(args, "pinn_seed", args.seed))},
        "optimizer": str(getattr(args, "optimizer", "projected_gradient")),
        "optimizer_criteria": (
            {"optimizer": "projected_gradient", "maxiter": int(getattr(args, "max_iter", 0)), "tol": 1e-6,
             "tol_meaning": "jaxopt ProjectedGradient error (norm of the projected-gradient step) <= tol"}
            if getattr(args, "optimizer", "projected_gradient") == "projected_gradient" else
            {"optimizer": "lbfgsb", **__import__("networkmodel.optimizers", fromlist=["x"]).lbfgsb_criteria()}),
        "model_code": int(args.model_code) if hasattr(args, "model_code") else None,
    }})


POSTERIOR_DISABLED_MESSAGE = (
    "Posterior sampling is disabled: its likelihood is not a normalized likelihood (one shared sigma, no "
    "N*log(sigma) term; see KNOWN_ISSUES.md N6), so the samples are not a posterior. A proper per-modality "
    "Gaussian likelihood is planned as its own phase. Set posterior_sampling = false."
)


def check_posterior_disabled(args: argparse.Namespace) -> None:
    """N6 (option C): refuse posterior sampling before any work is done."""
    if bool(getattr(args, "posterior_sampling", False)):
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
        if args.n_starts <= 1:
            best_x, _, best_f = problem.solve(theta_start, maxiter=args.max_iter)
            return np.asarray(best_x, float), float(best_f)
        out = os.path.join(args.output_dir, "empirical_bayes", label)
        ctx = InferenceContext(objective_fun=problem.objective, theta0=theta_start, lower=xl, upper=xu, mode=mode,
                               output_dir=out, parameter_names=parameter_names, maxiter=args.max_iter, tol=1e-6,
                               optimizer=args.optimizer)
        ms = run_multistart(ctx, n_starts=args.n_starts, seed=args.seed, max_workers=args.cores)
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
    s_all = [s for s, _ in scales.values()]
    update_metadata(output_dir, {"observable_scaling": {
        "mode": sys.observable_data[0]["observable_scaling"], "n_series": len(s_all),
        "scale_min": min(s_all), "scale_max": max(s_all), "n_scale_not_positive": sum(s <= 0.0 for s in s_all)}})
    logger.info("[Observables] %d series; scales %.4g to %.4g; %d not positive.", len(s_all), min(s_all), max(s_all),
                sum(s <= 0.0 for s in s_all))


def initialize_run_contract(args: argparse.Namespace) -> argparse.Namespace:
    """Create output/provenance files after config and CLI precedence are resolved."""
    from common.results import attach_file_console_logger, ensure_result_dir, write_command, write_metadata, \
        write_resolved_config
    from config.config import setup_logger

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
        inputs=[args.kinase_net, args.tf_net, args.ms, args.rna, args.phospho, args.kinopt, args.tfopt],
        extra=_runtime_metadata_extra(args),
    )
    return args


def _import_runtime_dependencies() -> None:
    """Import networkmodel runtime modules only after --conf selected the config file."""
    global np, pd, save_dashboard_bundle, run_hyperparameter_scan, run_sensitivity_analysis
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
    from networkmodel.dashboard_bundle import save_dashboard_bundle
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

def main():
    """Run the networkmodel entry point

    Returns:
        Computed result from this routine.

    Raises:
        ValueError: When inputs are inconsistent or unsupported.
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

    # 1) Load
    df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta_map, tf_beta_map = load_data(args)
    # Provenance of the external KinOpt/TFOpt result files (sha256, optional Metadata sheet,
    # or "priors: none" when absent); see common/external_results.py.
    from common.results import update_metadata
    import networkmodel.io as _nm_io
    update_metadata(args.output_dir, {"external_results": list(_nm_io.EXTERNAL_RESULTS_PROVENANCE)})
    # N7: how the observations were scaled (method, baseline time, series skipped for a bad baseline).
    update_metadata(args.output_dir, {"scaling": {k: dict(v) for k, v in _nm_io.SCALING_REPORT.items()}})

    if args.normalize_fc_steady:
        df_prot = normalize_fc_to_t0(df_prot)
        df_pho = normalize_fc_to_t0(df_pho)
        logger.info("[Data] Normalized protein and phospho FC to t=0.")

    # base = df_rna[df_rna["time"] == 4.0].set_index("protein")["fc"]
    # df_rna["fc"] = df_rna.apply(lambda r: r["fc"] / base.get(r["protein"], np.nan), axis=1)
    # df_rna = df_rna.dropna(subset=["fc"])

    df_prot_raw = df_prot.copy()

    # -------------------------------------------------------------------------
    # STRICT MECHANISTIC PHOSPHO FILTER (drop any (protein, psite) not in df_kin)
    # -------------------------------------------------------------------------
    for _df in (df_kin, df_pho):
        _df["protein"] = _df["protein"].astype(str).str.strip()
    df_kin["psite"] = df_kin["psite"].astype(str).str.strip()
    df_pho["psite"] = df_pho["psite"].astype(str).str.strip()

    kin_site_pairs = set(zip(df_kin["protein"].values, df_kin["psite"].values))

    n_before = len(df_pho)
    pairs = list(zip(df_pho["protein"].values, df_pho["psite"].values))
    keep = np.fromiter(((p, s) in kin_site_pairs for (p, s) in pairs), dtype=bool, count=len(pairs))
    df_pho = df_pho.loc[keep].copy()

    logger.info(f"[Phospho] Mechanistic site filter: {n_before} → {len(df_pho)} (dropped {n_before - len(df_pho)})")

    if args.enable_network_preprocessing:
        from networkpruning import NetworkPreprocessingConfig, preprocess_networkmodel_frames
        prep_config = NetworkPreprocessingConfig.from_args(args)
        if getattr(args, "network_preprocessing_keep_self_loops", False):
            prep_config = NetworkPreprocessingConfig(
                min_triplet_score=prep_config.min_triplet_score,
                discovery_threshold=prep_config.discovery_threshold,
                min_support_count=prep_config.min_support_count,
                max_triplets=prep_config.max_triplets,
                batch_size=prep_config.batch_size,
                enable_motifs=prep_config.enable_motifs,
                enable_identifiability=prep_config.enable_identifiability,
                prune_self_loops=False,
                prune_missing_observations=prep_config.prune_missing_observations,
                output_subdir=prep_config.output_subdir,
                export_sparse_tensor=prep_config.export_sparse_tensor,
                generate_plots=prep_config.generate_plots,
                export_csv=prep_config.export_csv,
            )
        n_kin_before = len(df_kin)
        df_kin, network_preprocessing_result = preprocess_networkmodel_frames(
            df_kin, df_tf, df_prot, df_pho, df_rna,
            config=prep_config, output_dir=args.output_dir, logger=logger,
        )
        worker_net_dir = Path(args.output_dir) / "networkpruning"
        worker_net_dir.mkdir(parents=True, exist_ok=True)
        worker_net_path = worker_net_dir / "pruned_network_for_workers.csv"
        df_kin.to_csv(worker_net_path, index=False)
        args.preprocessed_kinase_net = str(worker_net_path)
        logger.info(
            "[NetworkPreprocessing] Kinase triplets retained: %d → %d",
            n_kin_before, len(df_kin),
        )

    # -------------------------------------------------------------------------
    # Keep ONLY proteins that are observed in at least one modality (prot/rna/phospho)
    # -------------------------------------------------------------------------
    # observed_proteins = (
    #         set(df_prot["protein"].unique())
    #         | set(df_rna["protein"].unique())
    #         | set(df_pho["protein"].unique())
    # )
    #
    # logger.info(f"[Data] Observed proteins (union prot/rna/phospho): {len(observed_proteins)}")

    # -------------------------------------------------------------------------
    # Sophisticated TF handling:
    # - Keep TF edges even if TF is not present in kinase network
    # - Proxy orphan TFs so build_tf_matrix can still be used:
    #     Priority 1: proxy to a target that is a kinase (df_kin["kinase"])  [feedback-like]
    #     Priority 2: proxy to a target that is a signaling protein with sites (df_kin["protein"])
    # - Rewrite TF edges to use proxy TF names (so TF columns exist in idx universe)
    # - Drop only edges that still cannot be represented after proxying
    # -------------------------------------------------------------------------

    if df_tf is None or df_tf.empty:
        df_tf_model = df_tf  # empty is fine
        idx = Index(df_kin, tf_interactions=df_tf_model, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map)
        logger.info("[TF] TF net empty; building Index without TF edges.")
    else:
        required = {"tf", "target"}
        missing = required - set(df_tf.columns)
        if missing:
            raise ValueError(f"TF net missing columns: {missing}. Found columns: {list(df_tf.columns)}")

        # proteins_with_sites = set(df_kin["protein"].unique())  # signaling layer “state-capable” proteins
        # kinase_set = set(df_kin["kinase"].unique())  # kinases (drivers / feedback proxies)

        proteins_with_sites = set(df_kin["protein"].unique())  # state-capable signaling proteins
        kinase_set = set(df_kin["kinase"].unique())

        # Build a target universe that includes anything the model might plausibly score or represent
        target_universe = (
                set(df_kin["protein"].unique())
                | set(df_kin["kinase"].unique())
                | set(df_prot["protein"].unique())
                | set(df_rna["protein"].unique())
                | set(df_pho["protein"].unique())
        )

        # Start with TF edges whose TARGET is in target_universe (not just proteins_with_sites)
        df_tf_model = df_tf[df_tf["target"].isin(target_universe)].copy()

        # Identify orphan TFs relative to signaling proteins-with-sites
        orphan_tfs = sorted(set(df_tf_model["tf"].unique()) - proteins_with_sites)

        # Build proxy map without modifying Index:
        # orphan TF -> proxy protein name (must be representable in idx universe)
        TF_PROXY_MAP = {}

        # Helper: score candidate proxies (optional; keeps deterministic but informed choice)
        def _proxy_score(orphan: str, candidate: str) -> float:
            score = 0.0
            if tf_beta_map and orphan in tf_beta_map:
                score += float(tf_beta_map[orphan])
            if kin_beta_map and candidate in kin_beta_map:
                score += float(kin_beta_map[candidate])
            return score

        for orphan in orphan_tfs:
            targets = df_tf_model.loc[df_tf_model["tf"] == orphan, "target"].astype(str)

            # Priority 1: targets that are kinases
            cand1 = [t for t in targets if t in kinase_set]

            # Priority 2: any signaling proteins-with-sites targets
            cand2 = [t for t in targets if t in proteins_with_sites]

            candidates = cand1 if cand1 else cand2
            if candidates:
                # Choose best candidate by score; deterministic tie-break by name
                best = sorted(candidates, key=lambda c: (-_proxy_score(orphan, c), c))[0]
                TF_PROXY_MAP[orphan] = best

        # Rewrite TF names to proxies where available
        if TF_PROXY_MAP:
            df_tf_model["tf_original"] = df_tf_model["tf"]
            df_tf_model["tf"] = df_tf_model["tf"].replace(TF_PROXY_MAP)

        # After proxying, enforce representability:
        # TF source must now be a signaling protein-with-sites (so idx/protein universe can include it)
        n_before_src = len(df_tf_model)
        df_tf_model = df_tf_model[df_tf_model["tf"].isin(proteins_with_sites)].copy()
        n_after_src = len(df_tf_model)

        # Optional: keep only columns used by build_tf_matrix
        keep_cols = [c for c in df_tf_model.columns if c in ("tf", "target", "alpha")]
        df_tf_model = df_tf_model[keep_cols].drop_duplicates()

        # Build Index with proxied TF net (Index proxy_map may still be used internally; we did not modify it)
        idx = Index(df_kin, tf_interactions=df_tf_model, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map)

        # Logging
        logger.info(f"[TF] TF edges in (raw): {len(df_tf)}")
        logger.info(
            f"[TF] TF edges after target-in-sites filter: {len(df_tf[df_tf['target'].isin(proteins_with_sites)])}")
        logger.info(f"[TF] Orphan TFs detected (vs proteins_with_sites): {len(orphan_tfs)}")
        logger.info(f"[TF] Orphan TFs proxied (external map): {len(TF_PROXY_MAP)}")
        if TF_PROXY_MAP:
            sample = list(TF_PROXY_MAP.items())[:25]
            logger.info(f"[TF] Proxy examples (orphan->proxy): {sample}" + (" ..." if len(TF_PROXY_MAP) > 25 else ""))
        logger.info(f"[TF] TF edges after proxy + TF-source representability: {n_before_src} → {n_after_src}")
        logger.info(f"[TF] TF edges final (deduped): {len(df_tf_model)}")

    # -------------------------------------------------------------------------
    # Restrict observations to proteins present in the model index
    # -------------------------------------------------------------------------
    n_prot_before = len(df_prot)
    n_rna_before = len(df_rna)
    n_pho_before = len(df_pho)

    df_prot = df_prot[df_prot["protein"].isin(idx.proteins)].copy()
    df_rna = df_rna[df_rna["protein"].isin(idx.proteins)].copy()
    df_pho = df_pho[df_pho["protein"].isin(idx.proteins)].copy()

    logger.info(
        f"[Data] Observation filtering by model index | "
        f"Protein: {n_prot_before} → {len(df_prot)}, "
        f"RNA: {n_rna_before} → {len(df_rna)}, "
        f"Phospho: {n_pho_before} → {len(df_pho)}"
    )
    # N7: the scaled observations used by the fit are saved with the run (raw input files are untouched).
    _obs_dir = os.path.join(args.output_dir, "observations_scaled")
    os.makedirs(_obs_dir, exist_ok=True)
    for _name, _df in (("protein", df_prot), ("rna", df_rna), ("phospho", df_pho)):
        _df.to_csv(os.path.join(_obs_dir, f"{_name}.csv"), index=False)

    # -------------------------------------------------------------------------
    # Build kinase input using observed protein trajectories
    # -------------------------------------------------------------------------
    df_prot_kin = df_prot_raw[df_prot_raw["protein"].isin(idx.kinases)].copy()
    kin_in = KinaseInput(idx.kinases, df_prot_kin)

    # Coverage diagnostics
    observed_kinases = set(df_prot_kin["protein"].unique())
    missing_kinases = [k for k in idx.kinases if k not in observed_kinases]

    logger.info(
        f"[KinaseInput] Initialized with {len(idx.kinases)} kinases | "
        f"Observed trajectories: {len(idx.kinases) - len(missing_kinases)} / {len(idx.kinases)}"
    )

    if missing_kinases:
        logger.warning(
            f"[KinaseInput] {len(missing_kinases)} kinases have NO observed protein FC "
            f"(defaulting to 1.0 driver): {missing_kinases[:25]}"
            + (" ..." if len(missing_kinases) > 25 else "")
        )

    # -------------------------------------------------------------------------
    # Final index summary
    # -------------------------------------------------------------------------
    logger.info(
        f"[Index] Model proteins: {len(idx.proteins)} | "
        f"Kinases: {len(idx.kinases)} | "
        f"Total sites: {idx.total_sites}"
    )

    # -----------------------------------------------------------------------------
    # FULL-UNIVERSE MODE (LEGACY / “args.model_code EVERYTHING” BEHAVIOR)
    # -----------------------------------------------------------------------------
    # Rationale
    # ---------
    # This pathway intentionally constructs the *largest possible* model universe by
    # ingesting BOTH:
    #   (i) the kinase–substrate signaling network (df_kin), and
    #   (ii) the TF–target transcriptional network (df_tf).
    #
    # Consequence: idx.proteins becomes the UNION of:
    #   - signaling targets ("protein" in df_kin)
    #   - kinases ("kinase" in df_kin) if they also appear as proteins/TFs in unions
    #   - TF sources ("tf" in df_tf)
    #   - TF targets ("target" in df_tf)
    #
    # This is the “model everything” philosophy: every entity that appears anywhere
    # in the regulatory or signaling topology is treated as part of the modeled state
    # space (mRNA + protein + phospho states, where applicable).
    #
    # Practical implications
    # ----------------------
    # 1) Orphan TFs:
    #    If a TF exists only in df_tf but does not have signaling sites in df_kin,
    #    Index may still include it in idx.proteins. The Index class can optionally
    #    *redirect* such orphan TFs to kinase proxies (proxy_map) to avoid creating
    #    unsupported signaling states; however the protein name still exists as a
    #    label in idx.proteins.
    #
    # 2) Kinase driving:
    #    KinaseInput is constructed using df_prot trajectories. If a kinase has no
    #    observed protein FC data, it defaults to a flat driver (1.0), and can still
    #    be scaled by the optimized multiplier c_k. This preserves solvability while
    #    implicitly assuming missing kinase dynamics.
    #
    # 3) Observation restriction:
    #    After idx is built, each observation table is restricted to idx.proteins.
    #    This ensures the optimizer scores only entities that the model explicitly
    #    represents, and prevents “unknown proteins” from leaking into the loss.
    #
    # When to use
    # -----------
    # Use this mode when you explicitly want the ODE system to represent the full
    # mechanistic + regulatory scope implied by the input networks, even if this
    # increases dimensionality and introduces entities with incomplete observability.
    # -----------------------------------------------------------------------------

    # # 2) Model index to include all TFs and kinases (full topology union)
    # idx = Index(df_kin, tf_interactions=df_tf, kin_beta_map=kin_beta_map, tf_beta_map=tf_beta_map)
    #
    # # Kinase activity input trajectories (data-driven when present; defaults otherwise)
    # kin_in = KinaseInput(idx.kinases, df_prot)
    # logger.info(f"[KinaseInput] Initialized with {len(idx.kinases)} kinases.")
    #
    # # Restrict observations to the modeled protein universe (TFs + kinases + targets)
    # df_prot = df_prot[df_prot["protein"].isin(idx.proteins)].copy()
    # df_rna = df_rna[df_rna["protein"].isin(idx.proteins)].copy()
    # df_pho = df_pho[df_pho["protein"].isin(idx.proteins)].copy()
    #
    # logger.info(f"[Index] Proteins in model (full-universe): {len(idx.proteins)}")

    # New: keep the config for logging, but don't treat it as a callable
    weight_cfg = build_weight_functions(
        method_protein=args.weighting_method_protein,
        method_rna=args.weighting_method_rna,
        time_grid=args.time_points_protein,
    )

    logger.info("[Weights] Protein weighting scheme: %s", weight_cfg["protein"])
    logger.info("[Weights] RNA weighting scheme: %s", weight_cfg["rna"])

    # The scalar JAX objective uses global lambdas, so use uniform per-row weights here
    df_prot["w"] = 1.0
    df_rna["w"] = 1.0

    # 3) Build W + TF
    # -------------------------------------------------------------------------
    # Network Matrix Construction
    # -------------------------------------------------------------------------
    # Build the kinase-substrate interaction matrix (W_global) and the
    # transcription factor regulatory matrix (tf_mat) in parallel for efficiency.
    #
    # W_global: Sparse matrix (sites × kinases) encoding kinase-substrate relationships
    # tf_mat:   Sparse matrix (genes × TFs) encoding TF-target regulatory relationships
    #
    # Both matrices form the mechanistic backbone of the ODE system and are used
    # throughout optimization to compute phosphorylation rates and transcriptional
    # regulation, respectively.
    # -------------------------------------------------------------------------
    W_global = build_W_parallel(df_kin, idx, n_cores=args.cores)
    tf_mat = build_tf_matrix(df_tf_model, idx, tf_beta_map=tf_beta_map, kin_beta_map=kin_beta_map)

    run_network_diagnostics(
        idx=idx,
        W_global=W_global,
        tf_mat=tf_mat,
        kin_input=kin_in,
        df_kin=df_kin,
        df_tf=df_tf_model,
        df_prot=df_prot,
        df_pho=df_pho,
        df_rna=df_rna,
        output_dir=args.output_dir,
        logger=logger,
    )

    # Generate labels for EVERY ROW in the matrix (one for every site in the model)
    all_site_labels = []
    for i, p in enumerate(idx.proteins):
        for s in idx.sites[i]:
            all_site_labels.append(f"{p}_{s}")

    # Convert to COO format to get row/col indices directly
    w_coo = W_global.tocoo()

    # Create a mapping array (faster than list comprehension for large networks)
    site_labels_arr = np.array(all_site_labels)
    kinase_labels_arr = np.array(idx.kinases)

    df_w_export = pd.DataFrame({
        'Site': site_labels_arr[w_coo.row],
        'Kinase': kinase_labels_arr[w_coo.col],
        'Weight': w_coo.data
    })

    df_w_export.to_csv(os.path.join(args.output_dir, "network_W_global.csv"), index=False)

    # 2. Save tf_mat (TF -> Target mRNA)
    tf_coo = tf_mat.tocoo()

    # (Rows = Targets, Cols = Source TFs)
    protein_labels_arr = np.array(idx.proteins)

    df_tf_export = pd.DataFrame({
        'Target': protein_labels_arr[tf_coo.row],  # Row indices -> Target Gene Names
        'Source_TF': protein_labels_arr[tf_coo.col],  # Col indices -> Source TF Names
        'Weight': tf_coo.data
    })

    df_tf_export.to_csv(os.path.join(args.output_dir, "network_tf_mat.csv"), index=False)

    # 3. Save KinaseInput (Observed Kinase Trajectories)
    df_kin_input = pd.DataFrame(
        kin_in.Kmat,
        index=idx.kinases,
        columns=[f"t_{t}" for t in kin_in.grid]
    )
    df_kin_input.to_csv(os.path.join(args.output_dir, "network_kinase_inputs.csv"))

    logger.info("[Output] Exporting network matrices with labels.")

    # Calculate TF degree normalization (using absolute sum to handle repressors)
    # This effectively normalizes the 'regulatory input' so genes with many TFs
    # don't have explode synthesis rates compared to genes with few TFs.
    tf_deg = np.asarray(np.abs(tf_mat).sum(axis=1)).ravel().astype(np.float64)
    tf_deg[tf_deg < 1e-12] = 1.0

    # Initialize Kinase Activity Multipliers (c_k) from Beta Priors
    # We use max(0.01) to prevent zero/negative activity in the log-space parameterization
    c_k_init = np.array([max(0.01, float(kin_beta_map.get(k, 1.0))) for k in idx.kinases])

    # 4) Defaults/system
    defaults = {
        "c_k": c_k_init,
        "A_i": np.ones(idx.N),
        "B_i": np.full(idx.N, 0.05),
        "C_i": np.full(idx.N, 0.5),
        "D_i": np.full(idx.N, 0.05),
        "Dp_i": np.full(idx.total_sites, 0.1),
        "E_i": np.ones(idx.N),
        "tf_scale": 1.0
    }

    # Model system of Data IO + ODE + solver + optimization
    # Create System object
    # This object encapsulates the model system and provides methods for data IO, ODE integration, solver setup, and optimization
    sys = System(idx, W_global, tf_mat, kin_in, defaults, tf_deg)

    if args.use_initial_condition_from_data:
        sys.attach_initial_condition_data(
            df_prot=df_prot,
            df_rna=df_rna,
            df_pho=df_pho
        )
        sys.set_initial_conditions()
        _dump_y0(sys, args.output_dir)
        logger.info("[Model] Initial conditions set from data.")
    # T1.2: set after the data-built state is written; under "steady_state_all" that state is only Newton's guess.
    sys.ic_policy = str(getattr(args, "initial_condition_policy", "data"))
    sys.steady_state_tol = float(getattr(args, "steady_state_tol", 1e-8))
    if sys.ic_policy != "data":
        logger.info("[Model] initial_condition_policy %s: the fit starts every solve at the steady state of its "
                    "parameters (tolerance %g).", sys.ic_policy, sys.steady_state_tol)

    # 5) Precompute loss data on solver time grid
    solver_times = np.unique(np.concatenate([args.time_points_protein, args.time_points_rna, args.time_points_phospho]))

    loss_data = prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, solver_times)
    from networkmodel.baselines import baseline_index  # baseline times defined once (N7)

    loss_data["prot_base_idx"] = baseline_index(solver_times, "protein")
    loss_data["rna_base_idx"] = baseline_index(solver_times, "rna")
    loss_data["pho_base_idx"] = baseline_index(solver_times, "phospho")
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
    from networkmodel.utils import ZERO_INFLUENCE_LABEL, apply_zero_influence_mask, zero_influence_parameters

    _zi = zero_influence_parameters(idx, W_global, tf_mat)
    _xl_design, _xu_design = np.array(xl, dtype=float, copy=True), np.array(xu, dtype=float, copy=True)
    xl, xu, zero_influence_mask, _zi_names = apply_zero_influence_mask(_zi, idx, slices, theta0, xl, xu)
    for _n in _zi_names:
        _why = (f"all edge weights <= {_zi['threshold']:g}" if _n.startswith("c_k[")
                else "protein without phosphosites; E_i acts only on site states")
        logger.warning("[Identifiability] %s: %s (%s; fixed at its start value).", _n, ZERO_INFLUENCE_LABEL, _why)
    for _s in _zi["sites_without_kinase_inflow"]:
        logger.warning("[Identifiability] site %s has no kinase inflow (all edge weights <= %g); its Dp_i only sets "
                       "the decay of its initial value (N24).", _s, _zi["threshold"])
    from common.results import update_metadata as _upd_meta

    _upd_meta(args.output_dir, {"zero_influence": {
        "threshold": _zi["threshold"], "rule": "c_k: |W| <= threshold * max(1, max|W|) counts as no edge and no TF output "
                                          "via the driver map; E_i: protein without phosphosites",
        "label": ZERO_INFLUENCE_LABEL, "fixed_parameters": _zi_names,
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
        elif name == "tf_scale":
            labels = ["tf_scale"]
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
    _prior_spec = _load_prior_spec(_prior_path)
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
                                           "pseudo_observation_weight": _pow}})
    logger.info("[Prior] %s: mode %s, strength %g, aggregation %s, %d parameters + %d hyperparameters "
                "(priors_resolved.csv); design-middle c_k centres: %s", _prior_path, nm_prior.mode,
                nm_prior.strength, nm_prior.aggregation, nm_prior.n, nm_prior.n_hyper,
                ", ".join(nm_prior.fallback_entities()) or "none")
    def _make_problem(_prior):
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
        return (
                pinn_config is not None
                and getattr(pinn_config, "enabled", False)
                and str(getattr(pinn_config, "mode", "off")).lower() in {"hybrid", "neuralode"}
                and pinn_spec is not None
                and getattr(pinn_spec, "n_neural_params", 0) > 0
        )

    def _simulate_current(theta):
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
        try:
            ms = run_multistart(ctx, n_starts=args.n_starts, seed=args.seed, max_workers=args.cores)
            # P3 decision 6: the status of every start and the start kept (lowest objective) in metadata.json.
            from common.results import update_metadata as _upd_ms

            _ms_cols = ["start_id", "convergence_status", "final_objective", "kkt_residual",
                        "number_of_iterations", "stop_reason", "selected_best", "restarts", "status_before_restart"]
            _ms_rows = ms["summary"].reindex(columns=_ms_cols).to_dict(orient="records")
            _upd_ms(args.output_dir, {"multistart": {
                "optimizer": args.optimizer, "n_starts": int(args.n_starts), "seed": int(args.seed),
                "start_rule": ("start 0 = the last empirical-Bayes optimum (metadata pooling); " if _pooled_start
                               else "start 0 = default parameters; ") + "start i >= 1 = the i-th log-uniform draw in physical space "
                              "(softplus of the raw box; DECISIONS_C1 item 3) from "
                              "numpy.random.default_rng(seed) (one stream; the per-start 'seed' column of "
                              "multistart_summary.csv is a label, not the stream seed)",
                "best_start_id": int(ms["best_start_id"]), "starts": _ms_rows,
                "status_counts": ms["summary"]["convergence_status"].value_counts().to_dict()}})
            for _r in _ms_rows:
                logger.info("[Multistart] start %s: %s, objective %.10g, KKT %.3g%s", _r["start_id"],
                            _r["convergence_status"], _r["final_objective"], _r.get("kkt_residual", float("nan")),
                            " (kept)" if _r["selected_best"] else "")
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
        except RuntimeError:
            logger.warning("Multistart failed; falling back to single-start solve.")
            best_x, opt_state, best_f = problem.solve(theta_start, maxiter=args.max_iter)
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

    if args.posterior_sampling:
        try:
            logger.info(
                "[Posterior] Requested standalone posterior sampling "
                "with warmup=%s, samples=%s.",
                args.posterior_num_warmup,
                args.posterior_num_samples,
            )

            run_config_path = write_posterior_payload(
                ctx=ctx,
                runner_args=args,
                lambdas=lambdas,
                output_dir=args.output_dir,
            )

            posterior_result = run_numpyro_posterior_standalone_processes(
                run_config_path=run_config_path,
                output_dir=args.output_dir,
                num_warmup=args.posterior_num_warmup,
                num_samples=args.posterior_num_samples,
                seed=args.seed,
                num_processes=4,
            )

            logger.info(
                "[Posterior] Complete | samples=%d | output_dir=%s",
                len(posterior_result["samples"]),
                posterior_result["output_dir"],
            )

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
                                    fit_gap=_fit_gap)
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

    bundle_path = save_dashboard_bundle(
        output_dir=args.output_dir,
        args=args,
        res=res,
        slices=slices,
        xl=xl,
        xu=xu,
        defaults=defaults,
        lambdas=lambdas,
        solver_times=solver_times,
        df_prot=df_prot,
        df_rna=df_rna,
        df_pho=df_pho,
        frechet_scores=frechet_scores,
        picked_index=int(I),
    )
    logger.info(f"[Dashboard] Saved dashboard bundle: {bundle_path}")

    if getattr(args, "export_fluxes", False) and not getattr(args, "export_time_resolved", False):
        logger.warning("[Output] --export-fluxes has no effect without --export-time-resolved.")
    if getattr(args, "export_time_resolved", False):
        # TIME_RESOLVED_EXPORT: the same code path as the standalone entry point (rebuild from this run's files).
        from networkmodel.time_resolved import export_time_resolved

        _tr = export_time_resolved(args.output_dir, export_fluxes=bool(getattr(args, "export_fluxes", False)))
        logger.info(f"[Output] Saved time-resolved export: {_tr}")

    # Finalize logging
    populate_standard_subdirs(args.output_dir)
    logger.info(f"[Complete] All results saved to: {args.output_dir}")


if __name__ == "__main__":
    try:
        mp.set_start_method("fork", force=True)
    except Exception:
        pass
    main()
