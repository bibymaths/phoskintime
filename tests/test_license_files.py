"""A6: the documentation licence (CC BY 4.0) and the third-party notice are stated, and LICENSE is the BSD-3-Clause text."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_licence_is_cc_by_4():
    text = (ROOT / "LICENSE-docs.md").read_text()
    assert "Creative Commons Attribution 4.0 International" in text and "CC BY 4.0" in text
    assert "BSD-3-Clause" in text  # the code stays BSD
    assert "LICENSE-docs.md" in (ROOT / "THIRD_PARTY.md").read_text()
    assert "CC BY 4.0" in (ROOT / "docs" / "license.md").read_text()
    assert "LICENSE-docs.md" in (ROOT / "README.md").read_text()


def test_third_party_notice_names_what_is_included():
    text = (ROOT / "THIRD_PARTY.md").read_text()
    for name in ("phoskintime-vis", "KaTeX", "Mermaid", "Zensical"):
        assert name in text
    # the notice the app stylesheet carries is also in the stylesheet itself
    assert "BioVisForge" in (ROOT / "phoskintime" / "networkmodel" / "app" / "static" / "app.css").read_text()


def test_licence_is_bsd_3_clause():
    assert "BSD 3-Clause" in (ROOT / "LICENSE").read_text() or "Redistribution and use" in (ROOT / "LICENSE").read_text()
