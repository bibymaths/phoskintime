"""Write data-mode metadata, the scalar-objective tables and simple per-layer prediction plots of a run.

Entry points: `write_mode_metadata` (``mode_metadata.json``), `write_scalar_result_tables` (``scalar_objective.csv``
and the legacy ``pareto_F.csv``) and `save_mode_plots`. Depends on `networkmodel.backend` (``DataMode``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from networkmodel.backend import DataMode


def write_mode_metadata(output_dir: str | Path, mode: DataMode, *, objective_value: float | None = None,
                        objective_backend: str = "sbmlsim least_squares (networkmodel.fit_sbmlsim)") -> Path:
    """Write ``mode_metadata.json``: data mode, available layers, active and skipped loss terms, backends.

    Args:
        output_dir (str | Path): Folder to write into (created).
        mode (DataMode): The run's data mode.
        objective_value (float | None): Written as ``scalar_objective`` when given.
        objective_backend (str): Label of the optimizer actually used.

    Returns:
        Path: The written JSON file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_mode": mode.data_mode,
        "available_layers": list(mode.available_layers),
        "active_loss_terms": list(mode.active_loss_terms),
        "skipped_loss_terms": list(mode.skipped_loss_terms),
        "objective_backend": str(objective_backend),  # the optimizer actually used (networkmodel.optimizers label)
        "solver_backend": "roadrunner / sbmlsim-core CVODE (the run's SBML model)",
    }
    if objective_value is not None:
        payload["scalar_objective"] = float(objective_value)
    path = out / "mode_metadata.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def write_scalar_result_tables(output_dir: str | Path, mode: DataMode, objective_values,
                               objective_backend: str = "sbmlsim least_squares (networkmodel.fit_sbmlsim)") -> dict[str, Path]:
    """Write the scalar objective tables and the mode metadata.

    Writes ``scalar_objective.csv`` (objective, data mode, active layers), ``pareto_F.csv`` (the objective column only,
    for legacy readers) and `write_mode_metadata` with the first objective value.

    Args:
        output_dir (str | Path): Folder to write into (created).
        mode (DataMode): The run's data mode.
        objective_values (array-like): Objective value(s); flattened.
        objective_backend (str): Label of the optimizer actually used.

    Returns:
        dict[str, Path]: ``scalar_objective``, ``legacy_objective`` and ``metadata`` paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    values = np.asarray(objective_values, dtype=float).reshape(-1)
    df = pd.DataFrame({
        "scalar_objective": values,
        "data_mode": mode.data_mode,
        "active_layers": ",".join(mode.available_layers),
    })
    scalar_path = out / "scalar_objective.csv"
    legacy_path = out / "pareto_F.csv"
    df.to_csv(scalar_path, index=False)
    df[["scalar_objective"]].to_csv(legacy_path, index=False)
    metadata_path = write_mode_metadata(out, mode, objective_value=float(values[0]) if values.size else None,
                                        objective_backend=objective_backend)
    return {"scalar_objective": scalar_path, "legacy_objective": legacy_path, "metadata": metadata_path}


def save_mode_plots(output_dir: str | Path, mode: DataMode, predictions: Mapping[str, pd.DataFrame]) -> dict[str, Path]:
    """Save one prediction plot (``<layer>_prediction.png``, 300 dpi) per available layer that has predictions.

    The x column is ``time`` (else the first column); the y column is ``pred_fc`` (else the last numeric column).

    Args:
        output_dir (str | Path): Folder to write into (created).
        mode (DataMode): The run's data mode (its ``available_layers`` are plotted).
        predictions (Mapping[str, pd.DataFrame]): Prediction table per layer; missing or empty tables are skipped.

    Returns:
        dict[str, Path]: layer -> plot path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for layer in mode.available_layers:
        df = predictions.get(layer)
        if df is None or df.empty:
            continue
        x_col = "time" if "time" in df.columns else df.columns[0]
        y_col = "pred_fc" if "pred_fc" in df.columns else df.select_dtypes(include=["number"]).columns[-1]
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(df[x_col], df[y_col], marker="o")
        ax.set_title(f"{layer} prediction")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        path = out / f"{layer}_prediction.png"
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
        paths[layer] = path
    return paths
