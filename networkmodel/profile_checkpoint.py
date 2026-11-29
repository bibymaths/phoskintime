"""Per-parameter checkpoints of the data-only profile run (DECISIONS_S4 item 2).

Infrastructure only: no profile mathematics. Each finished worker (the reference and every parameter) is saved to
``<output_dir>/profile_checkpoints/<key>.json``, written atomically (temporary file, then rename). A restarted run takes
a finished result from there instead of launching the worker again. The key is a hash of everything the result depends
on: the payload (fitted values, bounds, parameter names, reference starts, run configuration), the input files, the
run's recorded settings and priors, the configuration file, the library source and the worker's own arguments. Any
change gives another key, so a stale result is never reused.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CHECKPOINT_DIR = "profile_checkpoints"
INPUT_KEYS = ("kinase_net", "tf_net", "ms", "rna", "phospho", "kinopt", "tfopt", "preprocessed_kinase_net")


def _add(h, label: str, data: bytes) -> None:
    h.update(f"{label}:{len(data)}:".encode())
    h.update(data)


def _add_file(h, label: str, path) -> None:
    p = Path(path)
    _add(h, label, p.read_bytes() if p.is_file() else b"<absent>")


def run_fingerprint(run_config_path: str | Path, output_dir: str | Path) -> str:
    """Hash of everything shared by all workers of one profile run."""
    from networkmodel.config import CONFIG_PATH

    h = hashlib.sha256()
    run_config_path, output_dir = Path(run_config_path), Path(output_dir)
    for p in sorted(run_config_path.parent.glob("*")):
        if p.is_file():
            _add_file(h, f"payload/{p.name}", p)
    cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
    for key in INPUT_KEYS:
        if cfg.get(key):
            _add_file(h, f"input/{key}", cfg[key])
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
    h = hashlib.sha256()
    _add(h, "run", run_hash.encode())
    _add(h, "worker", name.encode())
    for i, part in enumerate(parts):
        _add(h, f"part{i}", part)
    return f"{name}_{h.hexdigest()[:24]}"


def save(output_dir: str | Path, key: str, payload: dict) -> None:
    d = Path(output_dir) / CHECKPOINT_DIR
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{key}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, d / f"{key}.json")


def load(output_dir: str | Path, key: str) -> dict | None:
    path = Path(output_dir) / CHECKPOINT_DIR / f"{key}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
