"""Owner decision 2026-12-02 (supersedes freeze decision A1): the documentation says that data_drive is the only
orphan-TF policy, why the former default proxy was removed (a self-feedback that is not in the input network, N31),
and that a TF falling back to its own state still needs constraints (V29). The release notes are rewritten in the
release preparation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_orphan_policy_statement_is_in_the_docs():
    text = " ".join((ROOT / "docs/Documentation/global/README.md").read_text().split())
    assert '`"data_drive"`' in text and "proxy" in text and "self-feedback" in text
    assert "not in the input network" in text
    assert "V29" in text
