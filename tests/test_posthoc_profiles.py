"""D2 P6: post-hoc profiles (``phoskintime analyze profiles``) are written under <out>/<run name>/ and never into the
finished run; the runner's in-run profiles keep their layout. Gated: a synthetic run, PHOSKINTIME_E2E=1."""
import hashlib
import json
import os

import pytest


def _snapshot(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_post_hoc_analyses_leave_the_finished_run_unchanged(tmp_path, monkeypatch):
    from phoskintime.networkmodel.analysis import run_analysis
    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    before = _snapshot(out)
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(conf))
    assert run_analysis("profiles", ["--runs", str(out), "--indices", "0"]) == 0
    assert run_analysis("temporal", ["--results-dir", str(out), "--samples", "16"]) == 0
    assert run_analysis("insights", ["--output-dir", str(out)]) == 0
    assert run_analysis("design", ["--runs", str(out), "--points", "2"]) == 0
    after = _snapshot(out)
    assert {k: v for k, v in after.items() if k in before} == before
    assert {k.parts[:2] for k in set(after) - set(before)} == {("analysis", n) for n in
                                                              ("profiles", "temporal", "insights", "design")}
    profiles = out / "analysis" / "profiles" / out.name / "profiles"
    assert (profiles / "profile_likelihood_summary.csv").is_file()
    for name in ("profiles", "temporal", "insights", "design"):
        assert json.loads((out / "analysis" / name / "record.json").read_text())["status"] == "ok"
