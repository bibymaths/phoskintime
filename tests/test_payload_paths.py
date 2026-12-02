"""A copied or moved run folder is read and written in place (V27, superseded by model_spec/): the profile workers
take the run folder they are given, and every path in model_spec/spec.json that points into the run is relative to
it (tests/test_problem.py rebuilds a moved run)."""
import shutil

import pytest


def test_profile_worker_writes_into_the_copy(tmp_path, monkeypatch):
    """The reference worker works in the folder it was given; the original run is not touched."""
    from networkmodel import ProfileWorker as pw

    original = tmp_path / "original"
    (original / "model_spec").mkdir(parents=True)
    (original / "model_spec" / "spec.json").write_text("{}")
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    class Stop(Exception):
        pass

    def stop(*a, **kw):
        raise Stop

    monkeypatch.setattr(pw, "load_problem", stop)
    with pytest.raises(Stop):
        pw.run_reference(run_dir=copy)
    assert (copy / "profile_workers" / "reference").is_dir()
    assert not (original / "profile_workers").exists()
