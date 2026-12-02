"""P4: a failed multistart is an error (no silent single-start fallback); metadata.json records what was requested,
completed and resumed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import networkmodel.BayesianInference as bi
from tests.test_multistart_checkpoint import _ctx


def _args(out, n_starts=3):
    import argparse

    return argparse.Namespace(output_dir=str(out), n_starts=n_starts, seed=0, cores=1, optimizer="projected_gradient",
                              multistart_parallel="threads", kinase_net=None, tf_net=None, ms=None, rna=None,
                              kinopt=None, tfopt=None)


def test_runner_multistart_failure_raises_and_is_recorded(tmp_path, monkeypatch):
    import networkmodel.runner as runner

    def boom(*a, **k):
        raise RuntimeError("All multistart optimization runs failed see optimization/multistart_summary.csv.")

    monkeypatch.setattr(runner, "run_multistart", boom, raising=False)
    with pytest.raises(RuntimeError, match="All multistart"):
        runner._run_fit_multistart(_ctx(tmp_path), _args(tmp_path), payload=None)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["multistart"]["requested"] == 3
    assert meta["multistart"]["status"] == "failed"
    assert "All multistart" in meta["multistart"]["error"]


def test_runner_has_no_single_start_fallback():
    import inspect

    import networkmodel.runner as runner

    assert "falling back to single-start" not in inspect.getsource(runner)


def test_runner_multistart_records_requested_completed_resumed(tmp_path, monkeypatch):
    import networkmodel.runner as runner

    monkeypatch.setattr(runner, "run_multistart", bi.run_multistart, raising=False)
    ms = runner._run_fit_multistart(_ctx(tmp_path), _args(tmp_path), payload=None)
    assert ms["resumed"] == []
    ms2 = runner._run_fit_multistart(_ctx(tmp_path), _args(tmp_path), payload=None)
    assert ms2["resumed"] == [0, 1, 2]
    meta = json.loads((tmp_path / "metadata.json").read_text())["multistart"]
    assert meta["requested"] == 3
    assert meta["completed"] == int(ms2["summary"]["success"].sum())
    assert meta["resumed"] == 3
    assert meta["resumed_start_ids"] == [0, 1, 2]
    assert meta["best_start_id"] == int(ms2["best_start_id"])


@pytest.mark.skipif(__import__("os").environ.get("PHOSKINTIME_E2E") != "1",
                    reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
@pytest.mark.parametrize("flags", [["--cores", "1"], ["--cores", "2", "--multistart-parallel", "processes"]],
                         ids=["sequential", "processes"])
def test_runner_rerun_resumes_from_checkpoints(tmp_path, flags, monkeypatch):
    """Synthetic runner run (2 starts), one start checkpoint removed, the same command again into the same folder:
    one start resumed, one recomputed, and the multistart tables identical to the first run."""
    import pandas as pd

    import tests.synthetic_network as syn

    real_write_inputs, kept = syn.write_inputs, {}

    def same_inputs(folder, **kw):
        """Write the inputs; on the rerun restore the first run's bytes (the xlsx writer stamps the creation time,
        and a changed input file correctly invalidates every checkpoint)."""
        paths = real_write_inputs(folder, **kw)
        for p in paths.values():
            if Path(p).is_file():
                if str(p) in kept:
                    Path(p).write_bytes(kept[str(p)])
                else:
                    kept[str(p)] = Path(p).read_bytes()
        return paths

    monkeypatch.setattr(syn, "write_inputs", same_inputs)
    run_networkmodel = syn.run_networkmodel
    out, _conf, rc = run_networkmodel(tmp_path, flags=flags)
    assert rc == 0, (tmp_path / "run.log").read_text()[-4000:]
    first = pd.read_csv(out / "optimization" / "multistart_parameters.csv")
    ckpts = sorted((out / "multistart_checkpoints").glob("start_0001_*.json"))
    assert len(ckpts) == 1
    ckpts[0].unlink()
    out, _conf, rc = run_networkmodel(tmp_path, flags=flags)
    assert rc == 0, (tmp_path / "run.log").read_text()[-4000:]
    meta = json.loads((out / "metadata.json").read_text())["multistart"]
    assert (meta["requested"], meta["resumed"], meta["resumed_start_ids"]) == (2, 1, [0])
    pd.testing.assert_frame_equal(first, pd.read_csv(out / "optimization" / "multistart_parameters.csv"),
                                  check_exact=True)
