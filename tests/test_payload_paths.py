"""V27: a copied or moved run folder is read and written in place; the payload's stored absolute output_dir and
payload_dir are ignored when the payload sits in <run>/posterior_payload/."""
import json
import shutil

import pytest


def _payload(run, stale):
    d = run / "posterior_payload"
    d.mkdir(parents=True)
    p = d / "posterior_run_config.json"
    p.write_text(json.dumps({"output_dir": str(stale), "payload_dir": str(stale / "posterior_payload")}))
    return p


def test_run_directories_follow_the_file(tmp_path):
    from networkmodel.PosteriorObjective import run_directories

    stale = tmp_path / "original"
    run = tmp_path / "copy"
    p = _payload(run, stale)
    out, payload = run_directories(p, json.loads(p.read_text()))
    assert out == run.resolve() and payload == (run / "posterior_payload").resolve()


def test_run_directories_fall_back_to_the_stored_paths(tmp_path):
    """A payload outside a posterior_payload folder (the EGFR provenance script) keeps its stored folders."""
    from networkmodel.PosteriorObjective import run_directories

    p = tmp_path / "elsewhere.json"
    cfg = {"output_dir": str(tmp_path / "o"), "payload_dir": str(tmp_path / "pl")}
    p.write_text(json.dumps(cfg))
    out, payload = run_directories(p, cfg)
    assert out == tmp_path / "o" and payload == tmp_path / "pl"


def test_profile_worker_writes_into_the_copy(tmp_path, monkeypatch):
    """The reference worker works in the folder it was given; the original run is not touched."""
    from networkmodel import ProfileWorker as pw

    original = tmp_path / "original"
    p = _payload(original, original)
    copy = tmp_path / "copy"
    shutil.copytree(original, copy)

    class Stop(Exception):
        pass

    def stop(**kw):
        raise Stop

    monkeypatch.setattr(pw, "build_networkmodel_posterior_context", stop)
    with pytest.raises(Stop):
        pw.run_reference(run_config_path=copy / "posterior_payload" / "posterior_run_config.json")
    assert (copy / "profile_workers" / "reference").is_dir()
    assert not (original / "profile_workers").exists()
