"""P6: post-hoc analyses write only under <run>/analysis/<name>/ (or a --out outside every run); a finished run is
never rewritten (phoskintime/common/posthoc.py)."""
from __future__ import annotations

import json

import pytest

from phoskintime.common.posthoc import (FinishedRunWriteError, PostHoc, analysis_dir, find_run_root, is_run_folder,
                            output_dir)


def _run(path):
    """A minimal finished run folder (the markers ``is_run_folder`` looks for)."""
    (path / "model_spec").mkdir(parents=True)
    (path / "model_spec" / "fit.json").write_text("{}")
    (path / "metadata.json").write_text("{}")
    (path / "parameter_status.csv").write_text("parameter\n")
    return path


def test_run_folder_markers(tmp_path):
    run = _run(tmp_path / "run")
    assert is_run_folder(run)
    assert not is_run_folder(tmp_path)
    # an analysis output with its own metadata.json (time_resolved) is not a run folder
    (run / "analysis" / "time_resolved").mkdir(parents=True)
    (run / "analysis" / "time_resolved" / "metadata.json").write_text("{}")
    assert not is_run_folder(run / "analysis" / "time_resolved")
    # an older run folder (no model_spec/) is recognised by metadata.json + command.txt
    old = tmp_path / "old"
    old.mkdir()
    (old / "metadata.json").write_text("{}")
    (old / "command.txt").write_text("x")
    assert is_run_folder(old)


def test_find_run_root_is_the_nearest_run_folder(tmp_path):
    run = _run(tmp_path / "run")
    assert find_run_root(run / "analysis" / "profiles" / "x") == run.resolve()
    assert find_run_root(run) == run.resolve()
    assert find_run_root(tmp_path / "elsewhere") is None


def test_default_output_is_the_runs_analysis_folder(tmp_path):
    run = _run(tmp_path / "run")
    assert output_dir("profiles", runs=[run]) == (run / "analysis" / "profiles").resolve()
    assert analysis_dir(run, "design") == run / "analysis" / "design"


def test_default_needs_exactly_one_run(tmp_path):
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
    with pytest.raises(ValueError, match="--out"):
        output_dir("profiles", runs=[a, b])
    with pytest.raises(ValueError, match="--out"):
        output_dir("counts", runs=[])


@pytest.mark.parametrize("rel", ["", "profiles", "analysis", "analysis/design", "plots/x", "model_spec"])
def test_writes_into_a_finished_run_are_refused(tmp_path, rel):
    run = _run(tmp_path / "run")
    with pytest.raises(FinishedRunWriteError):
        output_dir("profiles", runs=[run], out=run / rel if rel else run)


def test_a_run_not_listed_is_protected_too(tmp_path):
    a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
    with pytest.raises(FinishedRunWriteError):
        output_dir("profiles", runs=[a], out=b / "tables")
    with pytest.raises(FinishedRunWriteError):
        output_dir("counts", out=b)  # analyses without a run argument are guarded as well


def test_allowed_outputs(tmp_path):
    run = _run(tmp_path / "run")
    assert output_dir("profiles", runs=[run], out=run / "analysis" / "profiles" / "sub") == \
        (run / "analysis" / "profiles" / "sub").resolve()
    assert output_dir("profiles", runs=[run], out=tmp_path / "elsewhere") == (tmp_path / "elsewhere").resolve()


def test_a_symlink_into_a_run_is_refused(tmp_path):
    run = _run(tmp_path / "run")
    (tmp_path / "link").symlink_to(run, target_is_directory=True)
    with pytest.raises(FinishedRunWriteError):
        output_dir("profiles", runs=[run], out=tmp_path / "link" / "tables")


def test_posthoc_record_and_path_guard(tmp_path):
    run = _run(tmp_path / "run")
    with PostHoc("design", runs=[run], settings={"points": 3}) as ph:
        assert ph.dir == (run / "analysis" / "design").resolve()
        p = ph.path("sub", "x.json")
        assert p.parent.is_dir() and p == ph.dir / "sub" / "x.json"
        with pytest.raises(FinishedRunWriteError):
            ph.path("..", "..", "parameter_status.csv")
        rec = json.loads((ph.dir / "record.json").read_text())
        assert rec["status"] == "running"
    rec = json.loads((run / "analysis" / "design" / "record.json").read_text())
    assert rec["analysis"] == "design" and rec["status"] == "ok" and rec["settings"] == {"points": 3}
    assert rec["runs"][0]["path"] == str(run.resolve())
    assert rec["runs"][0]["fit_json_sha256"] and rec["runs"][0]["metadata_sha256"]
    assert "git_commit" in rec["code"] and "code_fingerprint" in rec["code"]
    assert rec["started_utc"] and rec["finished_utc"] and rec["error"] is None


def test_posthoc_records_a_failure(tmp_path):
    run = _run(tmp_path / "run")
    with pytest.raises(RuntimeError):
        with PostHoc("insights", runs=[run]):
            raise RuntimeError("boom")
    rec = json.loads((run / "analysis" / "insights" / "record.json").read_text())
    assert rec["status"] == "failed" and "boom" in rec["error"]
    with PostHoc("temporal", runs=[run]) as ph:  # a failure the analysis handles itself
        ph.error = "rebuild failed"
    rec = json.loads((run / "analysis" / "temporal" / "record.json").read_text())
    assert rec["status"] == "failed" and rec["error"] == "rebuild failed"


def test_posthoc_leaves_the_run_unchanged(tmp_path):
    import hashlib

    run = _run(tmp_path / "run")

    def snap():
        return {p.relative_to(run): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in run.rglob("*") if p.is_file()}

    before = snap()
    with PostHoc("design", runs=[run]) as ph:
        ph.path("a.txt").write_text("x")
    after = snap()
    assert {k: v for k, v in after.items() if k in before} == before
    assert all(k.parts[:2] == ("analysis", "design") for k in set(after) - set(before))


def test_design_report_finds_the_profile_reference(tmp_path):
    """T1.6 reads the in-run reference (profiles/), else the post-hoc one (analysis/profiles/<run>/profiles/), else
    the one under --profiles-dir; the file used is reported."""
    from phoskintime.networkmodel.analysis.design_report import profile_reference_file

    run = _run(tmp_path / "run")
    assert profile_reference_file(run) is None
    post = run / "analysis" / "profiles" / "run" / "profiles" / "profile_reference.json"
    post.parent.mkdir(parents=True)
    post.write_text("{}")
    assert profile_reference_file(run) == post
    other = tmp_path / "ms" / "run" / "profiles" / "profile_reference.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}")
    assert profile_reference_file(run, profiles_dir=tmp_path / "ms") == other
    inrun = run / "profiles" / "profile_reference.json"
    inrun.parent.mkdir()
    inrun.write_text("{}")
    assert profile_reference_file(run) == inrun
    assert profile_reference_file(run, profiles_dir=tmp_path / "ms") == other  # an explicit folder wins
