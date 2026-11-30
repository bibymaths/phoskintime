"""Project paths from the [paths] table of config.toml (shared by logging and the stand-alone table tool).

The protwise ODE pipeline and its [ode] configuration were removed in v0.7.0; this module keeps only the paths.
The network model reads its own settings from [networkmodel] (networkmodel/config.py, config_loader.py).
"""
from pathlib import Path

from config_loader import load

_CFG = load("local", "paths")
_ROOT = Path(_CFG["_root"])
_PATHS = _CFG.get("_paths", {}) or {}

# Treat empty strings in [paths] as missing values.
_DATA_DIR_RAW = str(_PATHS.get("data_dir") or "data").strip()
_RESULTS_DIR_RAW = str(_PATHS.get("results_dir") or "results").strip()
_LOGS_DIR_RAW = str(_PATHS.get("logs_dir") or "").strip()

DATA_DIR = _ROOT / (_DATA_DIR_RAW or "data")
RESULTS_DIR = _ROOT / (_RESULTS_DIR_RAW or "results")
LOGS_DIR = _ROOT / (_LOGS_DIR_RAW or str(RESULTS_DIR / "logs"))

# Default log folder of setup_logger (the network model redirects its file logs into each run's folder).
LOG_DIR = LOGS_DIR / "phoskintime_logs"
# Default output folder of the stand-alone tools (common/utils/tables.py).
OUT_DIR = RESULTS_DIR
