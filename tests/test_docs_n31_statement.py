"""Freeze decision A1: the documentation and the release notes say that the default `proxy` policy introduces a
self-feedback that is not in the network, that `state` is the correct structure, and that it needs constraints (V29)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_orphan_policy_statement_is_in_the_docs_and_the_release_notes():
    for path in ("docs/Documentation/global/README.md", "release-notes/v0.7.0.md"):
        text = " ".join((ROOT / path).read_text().split())
        assert "self-feedback" in text and "not in the network" in text, path
        assert "V29" in text, path
        assert "correct structure" in text or "structurally correct" in text, path


def test_the_future_issue_is_in_the_roadmap():
    assert "issues/86" in (ROOT / "ROADMAP.md").read_text()
