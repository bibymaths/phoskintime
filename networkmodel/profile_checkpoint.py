"""Per-parameter checkpoints of the data-only profile run (DECISIONS_S4 item 2).

Infrastructure only: no profile mathematics. Each finished worker (the reference and every parameter) is saved to
``<output_dir>/profile_checkpoints/<key>.json``, written atomically (temporary file, then rename). A restarted run takes
a finished result from there instead of launching the worker again. The key is a hash of everything the result depends
on: the model specification (model_spec/: fitted values, bounds, parameter names, reference starts, settings), the
input files, the run's recorded settings and priors, the configuration file, the library source and the worker's own
arguments. Any change gives another key, so a stale result is never reused.
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib import metadata as _metadata
from pathlib import Path

CHECKPOINT_DIR = "profile_checkpoints"


def _add(h, label: str, data: bytes) -> None:
    """Feed ``label``, the length of ``data`` and ``data`` itself into the hash object ``h``."""
    h.update(f"{label}:{len(data)}:".encode())
    h.update(data)


def _add_file(h, label: str, path) -> None:
    """Feed the bytes of the file at ``path`` into ``h`` under ``label`` (``b"<absent>"`` when it is not a file)."""
    p = Path(path)
    _add(h, label, p.read_bytes() if p.is_file() else b"<absent>")


SOFTWARE = ("jax", "jaxlib", "diffrax", "equinox", "optimistix", "lineax", "jaxopt", "numpy", "scipy", "pandas")


def software_versions() -> dict:
    """Versions of the packages the profile numbers depend on.

    Returns:
        dict: {package name: installed version} for every name in ``SOFTWARE``; an empty string for a package that is
        not installed.
    """
    out = {}
    for name in SOFTWARE:
        try:
            out[name] = _metadata.version(name)
        except _metadata.PackageNotFoundError:
            out[name] = ""
    return out


def run_fingerprint(output_dir: str | Path) -> str:
    """Hash of everything shared by all workers of one profile run.

    The SHA-256 covers the software versions, every file in ``<output_dir>/model_spec/`` (the model specification),
    the input files it names (inputs and the pruned kinase network, resolved against the run folder),
    ``priors_resolved.csv`` and the ``effective_settings`` of ``metadata.json`` in ``output_dir``, the networkmodel
    configuration file, and the source of ``config_loader.py``, ``networkmodel/*.py`` and ``common/*.py``.

    Args:
        output_dir (str | Path): The run folder.

    Returns:
        str: The hexadecimal digest.
    """
    from networkmodel.config import CONFIG_PATH
    from networkmodel.problem import SPEC_DIR, SPEC_FILE, resolve_in_run

    h = hashlib.sha256()
    _add(h, "software", json.dumps(software_versions(), sort_keys=True).encode())
    output_dir = Path(output_dir)
    spec_dir = output_dir / SPEC_DIR
    for p in sorted(spec_dir.glob("*")):
        if p.is_file():
            _add_file(h, f"model_spec/{p.name}", p)
    try:
        spec = json.loads((spec_dir / SPEC_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        spec = {}
    records = dict(spec.get("inputs") or {})
    if spec.get("preprocessed_kinase_net"):
        records["preprocessed_kinase_net"] = spec["preprocessed_kinase_net"]
    for key in sorted(records):
        _add_file(h, f"input/{key}", resolve_in_run(records[key]["path"], output_dir))
    _add_file(h, "priors_resolved", output_dir / "priors_resolved.csv")
    meta = output_dir / "metadata.json"
    if meta.is_file():
        eff = json.loads(meta.read_text(encoding="utf-8")).get("effective_settings") or {}
        _add(h, "effective_settings", json.dumps(eff, sort_keys=True).encode())
    _add_file(h, "config", CONFIG_PATH)
    root = Path(__file__).resolve().parent.parent
    for p in [root / "config_loader.py", *sorted((root / "networkmodel").glob("*.py")),
              *sorted((root / "common").glob("*.py"))]:
        _add_file(h, f"source/{p.relative_to(root)}", p)
    return h.hexdigest()


def worker_key(run_hash: str, name: str, *parts: bytes) -> str:
    """Checkpoint key of one worker.

    Args:
        run_hash (str): The run fingerprint from ``run_fingerprint``.
        name (str): The worker name (e.g. ``"reference"`` or ``"param_0003"``); also the key's prefix.
        *parts (bytes): The worker's own arguments, hashed in order.

    Returns:
        str: ``"<name>_<first 24 hex digits of the SHA-256>"``.
    """
    h = hashlib.sha256()
    _add(h, "run", run_hash.encode())
    _add(h, "worker", name.encode())
    for i, part in enumerate(parts):
        _add(h, f"part{i}", part)
    return f"{name}_{h.hexdigest()[:24]}"


def save(output_dir: str | Path, key: str, payload: dict, *, subdir: str = CHECKPOINT_DIR) -> None:
    """Write ``payload`` as JSON to ``<output_dir>/<subdir>/<key>.json`` atomically.

    The JSON goes to a temporary file in the same folder first, which is then renamed onto the target.

    Args:
        output_dir (str | Path): The run's output folder.
        key (str): The checkpoint key from ``worker_key``.
        payload (dict): The JSON-serialisable worker result.
        subdir (str): The checkpoint folder (default ``profile_checkpoints``).
    """
    d = Path(output_dir) / subdir
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{key}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, d / f"{key}.json")


def load(output_dir: str | Path, key: str, *, subdir: str = CHECKPOINT_DIR) -> dict | None:
    """Read the checkpoint ``key`` from ``<output_dir>/<subdir>``.

    Args:
        output_dir (str | Path): The run's output folder.
        key (str): The checkpoint key from ``worker_key``.
        subdir (str): The checkpoint folder (default ``profile_checkpoints``).

    Returns:
        dict | None: The saved payload, or None when the file is absent or is not valid JSON.
    """
    path = Path(output_dir) / subdir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # damaged (e.g. a crash before the data reached the disk): recompute
        return None
