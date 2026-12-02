"""P4: per-start multistart checkpoints; a restarted run computes only the missing starts and gives the same outputs.

Infrastructure only; the optimizer, the starts and the selection are unchanged. The objective is a small synthetic
quadratic; the "processes" mode is exercised with an in-process stand-in for the worker pool (the real pool rebuilds
the objective from a run payload; the end-to-end check is gated by PHOSKINTIME_E2E in tests/test_slsqp.py).
"""
from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import networkmodel.BayesianInference as bi
from networkmodel.backend import DataMode

N_STARTS = 5
CSVS = ("multistart_summary.csv", "multistart_parameters.csv", "best_fit.csv")
_REAL_RUN_ONE_START = bi._run_one_start


class Killed(Exception):
    """Stands for the death of the process in the middle of the multistart."""


def _ctx(out, maxiter=12):
    mode = DataMode(("mrna", "protein"), "mrna+protein", True, True, False)
    target = jnp.asarray([0.2, 0.8, 0.4])
    return bi.InferenceContext(
        objective_fun=lambda x: jnp.sum((x - target) ** 2) + 0.1 * jnp.sum(jnp.sin(5.0 * x)),
        theta0=np.asarray([0.5, 0.5, 0.5]), lower=np.zeros(3), upper=np.ones(3), mode=mode, output_dir=out,
        parameter_names=("k_tx", "k_tl", "k_ph"), maxiter=maxiter)


def _tables(out):
    frames = {}
    for name in CSVS:
        df = pd.read_csv(out / "optimization" / name)
        frames[name] = df.drop(columns=["runtime_seconds"], errors="ignore")
    return frames


def _assert_same_outputs(a, b):
    ta, tb = _tables(a), _tables(b)
    for name in CSVS:
        pd.testing.assert_frame_equal(ta[name], tb[name], check_exact=True)


def _counting(monkeypatch, *, kill_at=None):
    """Wrap _run_one_start: record the started start ids; raise Killed when start ``kill_at`` is reached."""
    real = _REAL_RUN_ONE_START
    calls = []

    def wrapped(ctx, start_id, seed, theta_start):
        if kill_at is not None and start_id == kill_at:
            raise Killed
        calls.append(int(start_id))
        return real(ctx, start_id, seed, theta_start)

    monkeypatch.setattr(bi, "_run_one_start", wrapped)
    return calls


def _fake_pool(monkeypatch, ctx_for, *, kill_after=None):
    """In-process stand-in for multistart_workers.solve_starts_in_processes (same signature, results per start
    through ``on_result``); raises Killed after ``kill_after`` starts."""
    import networkmodel.multistart_workers as mw

    dispatched = []

    def fake(payload, items, *, n_workers, threads=1, on_result=None):
        out = []
        for k, (i, s, th) in enumerate(items):
            if kill_after is not None and k == kill_after:
                raise Killed
            dispatched.append(int(i))
            res = _REAL_RUN_ONE_START(ctx_for(), int(i), int(s), np.asarray(th, dtype=np.float64))
            if on_result is not None:
                on_result(*res)
            out.append(res)
        return out

    monkeypatch.setattr(mw, "solve_starts_in_processes", fake)
    return dispatched


def test_sequential_resume_recomputes_only_missing_starts(tmp_path, monkeypatch):
    ref, run = tmp_path / "ref", tmp_path / "run"
    full = bi.run_multistart(_ctx(ref), n_starts=N_STARTS, seed=3, checkpoint="fp")
    assert full["resumed"] == []

    _counting(monkeypatch, kill_at=3)
    with pytest.raises(Killed):
        bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, checkpoint="fp")
    assert len(list((run / "multistart_checkpoints").glob("*.json"))) == 3  # starts 0, 1, 2 persisted

    calls = _counting(monkeypatch)
    resumed = bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, checkpoint="fp")
    assert sorted(calls) == [3, 4]
    assert resumed["resumed"] == [0, 1, 2]
    assert resumed["best_start_id"] == full["best_start_id"]
    _assert_same_outputs(ref, run)


def test_threads_resume_recomputes_only_missing_starts(tmp_path, monkeypatch):
    ref, run = tmp_path / "ref", tmp_path / "run"
    full = bi.run_multistart(_ctx(ref), n_starts=N_STARTS, seed=3, max_workers=2, parallel="threads",
                             checkpoint="fp")
    assert full["parallel"] == "threads"

    _counting(monkeypatch, kill_at=4)
    with pytest.raises(Killed):
        bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, max_workers=2, parallel="threads", checkpoint="fp")
    saved = {json.loads(p.read_text())["start_id"] for p in (run / "multistart_checkpoints").glob("*.json")}
    assert saved and 4 not in saved  # start 4 only starts after one of 0-3 finished

    calls = _counting(monkeypatch)
    resumed = bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, max_workers=2, parallel="threads",
                                checkpoint="fp")
    assert sorted(calls) == sorted(set(range(N_STARTS)) - saved)
    assert resumed["resumed"] == sorted(saved)
    assert resumed["best_start_id"] == full["best_start_id"]
    _assert_same_outputs(ref, run)


def test_processes_resume_dispatches_only_missing_starts(tmp_path, monkeypatch):
    ref, run = tmp_path / "ref", tmp_path / "run"
    payload = tmp_path / "posterior_run_config.json"
    payload.write_text("{}")
    _fake_pool(monkeypatch, lambda: _ctx(ref))
    full = bi.run_multistart(_ctx(ref), n_starts=N_STARTS, seed=3, max_workers=2, parallel="processes",
                             payload=payload, checkpoint="fp")
    assert full["parallel"] == "processes"

    _fake_pool(monkeypatch, lambda: _ctx(run), kill_after=2)
    with pytest.raises(Killed):
        bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, max_workers=2, parallel="processes",
                          payload=payload, checkpoint="fp")
    assert len(list((run / "multistart_checkpoints").glob("*.json"))) == 2  # persisted as each start finished

    dispatched = _fake_pool(monkeypatch, lambda: _ctx(run))
    resumed = bi.run_multistart(_ctx(run), n_starts=N_STARTS, seed=3, max_workers=2, parallel="processes",
                                payload=payload, checkpoint="fp")
    assert dispatched == [2, 3, 4]
    assert resumed["resumed"] == [0, 1]
    _assert_same_outputs(ref, run)


@pytest.mark.parametrize("change", [
    {"checkpoint": "other-run-fingerprint"},
    {"seed": 4},
    {"n_starts": N_STARTS + 1},
    {"maxiter": 13},
])
def test_changed_fingerprint_ignores_old_checkpoints(tmp_path, monkeypatch, change):
    bi.run_multistart(_ctx(tmp_path), n_starts=N_STARTS, seed=3, checkpoint="fp")
    calls = _counting(monkeypatch)
    kw = {"n_starts": N_STARTS, "seed": 3, "checkpoint": "fp"}
    kw.update({k: v for k, v in change.items() if k != "maxiter"})
    res = bi.run_multistart(_ctx(tmp_path, maxiter=change.get("maxiter", 12)), **kw)
    assert res["resumed"] == []
    assert sorted(calls) == list(range(kw["n_starts"]))


def test_no_checkpoint_without_fingerprint(tmp_path):
    res = bi.run_multistart(_ctx(tmp_path), n_starts=2, seed=0)
    assert res["resumed"] == []
    assert not (tmp_path / "multistart_checkpoints").exists()


def test_checkpoint_record_holds_start_seed_vector_row_and_theta(tmp_path):
    res = bi.run_multistart(_ctx(tmp_path), n_starts=2, seed=5, checkpoint="fp")
    recs = sorted((json.loads(p.read_text()) for p in (tmp_path / "multistart_checkpoints").glob("*.json")),
                  key=lambda r: r["start_id"])
    assert [r["start_id"] for r in recs] == [0, 1]
    assert [r["seed"] for r in recs] == [5, 6]
    params = res["parameters"].set_index("start_id")
    for r in recs:
        assert r["row"]["start_id"] == r["start_id"]
        np.testing.assert_array_equal(np.asarray(r["theta"]),
                                      params.loc[r["start_id"], ["k_tx", "k_tl", "k_ph"]].to_numpy(dtype=float))
        assert len(r["theta_start"]) == 3
    assert not list((tmp_path / "multistart_checkpoints").glob(".*.tmp"))  # atomic write leaves no temp file


def test_failed_starts_are_not_checkpointed(tmp_path):
    ctx = _ctx(tmp_path)
    from dataclasses import replace

    ctx = replace(ctx, objective_fun=lambda x: jnp.asarray(jnp.nan))
    with pytest.raises(RuntimeError, match="All multistart optimization runs failed"):
        bi.run_multistart(ctx, n_starts=2, seed=0, checkpoint="fp")
    assert not list((tmp_path / "multistart_checkpoints").glob("*.json"))


def test_run_fingerprint_depends_on_inputs_and_settings(tmp_path):
    from networkmodel import multistart_checkpoint as msc

    inp = tmp_path / "ms.csv"
    inp.write_text("a\n1\n")
    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": {"seed": 1}}))
    h0 = msc.run_fingerprint(tmp_path, [inp])
    assert msc.run_fingerprint(tmp_path, [inp]) == h0
    inp.write_text("a\n2\n")
    h1 = msc.run_fingerprint(tmp_path, [inp])
    assert h1 != h0
    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": {"seed": 2}}))
    assert msc.run_fingerprint(tmp_path, [inp]) != h1
    (tmp_path / "priors_resolved.csv").write_text("x\n")
    assert msc.run_fingerprint(tmp_path, [inp]) not in (h0, h1)
