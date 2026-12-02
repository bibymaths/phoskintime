"""Per-start checkpoints of the multistart fit (P4).

Infrastructure only: no optimisation mathematics. Each finished start (its id, seed label, start vector, summary row and
fitted θ) is saved to ``<output_dir>/multistart_checkpoints/<key>.json`` as soon as it finishes, written atomically
(``profile_checkpoint.save``: temporary file, then rename). A rerun of the same command into the same output folder
takes the finished starts from there and computes only the missing ones. Starts are independent and their start
vectors are fixed by the seed, so the outputs and the selected start equal those of an uninterrupted run.

The key of a start is a hash of everything its result depends on: the run fingerprint (``run_fingerprint``: software
versions, input files, ``priors_resolved.csv``, the ``effective_settings`` of ``metadata.json``, the configuration file
and the library source) and the start's own arguments (``start_key``: start vector, base start, bounds, fixed
coordinates, parameter names, optimizer and its limits, number of starts, base seed, parallel mode). Any change gives
another key, so a stale result is never reused. Failed starts are not saved; a rerun tries them again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from networkmodel import profile_checkpoint as _pc

CHECKPOINT_DIR = "multistart_checkpoints"


def run_fingerprint(output_dir: str | Path, input_files: Iterable[str | Path | None]) -> str:
    """Hash of everything shared by all starts of one multistart run.

    The SHA-256 covers the software versions, the bytes of every input file (``None`` entries skipped),
    ``priors_resolved.csv`` and the ``effective_settings`` of ``metadata.json`` in ``output_dir``, the networkmodel
    configuration file, and the source of ``config_loader.py``, ``networkmodel/*.py`` and ``common/*.py``.

    Args:
        output_dir (str | Path): The run's output folder.
        input_files (Iterable[str | Path | None]): The run's input files.

    Returns:
        str: The hexadecimal digest.
    """
    from networkmodel.config import CONFIG_PATH

    output_dir = Path(output_dir)
    h = hashlib.sha256()
    _pc._add(h, "software", json.dumps(_pc.software_versions(), sort_keys=True).encode())
    for i, p in enumerate(p for p in input_files if p is not None):
        _pc._add_file(h, f"input/{i}", p)
    _pc._add_file(h, "priors_resolved", output_dir / "priors_resolved.csv")
    meta = output_dir / "metadata.json"
    eff = {}
    if meta.is_file():
        eff = json.loads(meta.read_text(encoding="utf-8")).get("effective_settings") or {}
    _pc._add(h, "effective_settings", json.dumps(eff, sort_keys=True).encode())
    _pc._add_file(h, "config", CONFIG_PATH)
    root = Path(__file__).resolve().parent.parent
    for p in [root / "config_loader.py", *sorted((root / "networkmodel").glob("*.py")),
              *sorted((root / "common").glob("*.py"))]:
        _pc._add_file(h, f"source/{p.relative_to(root)}", p)
    return h.hexdigest()


def _array_bytes(x, dtype=np.float64) -> bytes:
    """Shape and raw bytes of ``x`` as ``dtype`` (``b"<none>"`` for None)."""
    if x is None:
        return b"<none>"
    a = np.ascontiguousarray(np.asarray(x, dtype=dtype))
    return repr(a.shape).encode() + b":" + a.tobytes()


def start_key(run_hash: str, ctx, *, n_starts: int, seed: int, parallel: str, start_id: int,
              theta_start: np.ndarray) -> str:
    """Checkpoint key of one start.

    Args:
        run_hash (str): The run fingerprint (``run_fingerprint``, or any string that identifies the run).
        ctx (InferenceContext): The fit's context (base start, bounds, fixed coordinates, names, optimizer settings).
        n_starts (int): Number of starts requested.
        seed (int): Base seed of the multistart.
        parallel (str): The parallel mode used ("sequential", "threads" or "processes").
        start_id (int): The start's id.
        theta_start (np.ndarray): The start vector.

    Returns:
        str: ``"start_<id>_<first 24 hex digits>"``.
    """
    settings = {
        "n_starts": int(n_starts), "seed": int(seed), "parallel": str(parallel), "start_id": int(start_id),
        "optimizer": str(ctx.optimizer), "maxiter": int(ctx.maxiter), "tol": repr(float(ctx.tol)),
        "parameter_names": list(ctx.parameter_names) if ctx.parameter_names is not None else None,
        "mode": [ctx.mode.data_mode, list(ctx.mode.available_layers), list(ctx.mode.active_loss_terms),
                 list(ctx.mode.skipped_loss_terms)],
    }
    return _pc.worker_key(
        run_hash, f"start_{int(start_id):04d}",
        json.dumps(settings, sort_keys=True).encode(),
        _array_bytes(theta_start), _array_bytes(ctx.theta0), _array_bytes(ctx.lower), _array_bytes(ctx.upper),
        _array_bytes(ctx.fixed_mask, bool), _array_bytes(ctx.fixed_values),
        _array_bytes(ctx.alpha_block_ids, np.int64), _array_bytes(ctx.beta_block_ids, np.int64),
    )


def _plain(v):
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serialisable: {type(v).__name__}")


def save(output_dir: str | Path, key: str, *, start_id: int, seed: int, theta_start: np.ndarray, row: dict,
         theta: np.ndarray) -> None:
    """Persist one finished start atomically under ``<output_dir>/multistart_checkpoints``.

    Floats are written with ``repr`` precision (JSON), so θ and the row read back bit-identical.

    Args:
        output_dir (str | Path): The run's output folder.
        key (str): The key from ``start_key``.
        start_id (int): The start's id.
        seed (int): The start's seed label.
        theta_start (np.ndarray): The start vector.
        row (dict): The start's summary row (``BayesianInference._run_one_start``).
        theta (np.ndarray): The start's fitted raw θ.
    """
    payload = json.loads(json.dumps({
        "start_id": int(start_id), "seed": int(seed),
        "theta_start": np.asarray(theta_start, dtype=np.float64).tolist(),
        "row": row, "theta": np.asarray(theta, dtype=np.float64).tolist(),
    }, default=_plain))
    _pc.save(output_dir, key, payload, subdir=CHECKPOINT_DIR)


def load(output_dir: str | Path, key: str, *, start_id: int, theta_start: np.ndarray) -> tuple[dict, np.ndarray] | None:
    """The saved ``(row, θ)`` of one start, or None when there is no usable checkpoint.

    A checkpoint is used only if it exists, is valid JSON, and holds the same start id and start vector.

    Args:
        output_dir (str | Path): The run's output folder.
        key (str): The key from ``start_key``.
        start_id (int): The start's id.
        theta_start (np.ndarray): The start vector.

    Returns:
        tuple[dict, np.ndarray] | None: The summary row and the fitted raw θ.
    """
    saved = _pc.load(output_dir, key, subdir=CHECKPOINT_DIR)
    if not saved:
        return None
    try:
        same = (int(saved["start_id"]) == int(start_id)
                and np.array_equal(np.asarray(saved["theta_start"], dtype=np.float64),
                                   np.asarray(theta_start, dtype=np.float64)))
        if not same or not saved["row"].get("success"):
            return None
        return dict(saved["row"]), np.asarray(saved["theta"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
