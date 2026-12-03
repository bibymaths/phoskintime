"""The references of the external tools (phoskintime.networkmodel.exchange.credits) and the pages written from them."""
from pathlib import Path

from phoskintime.networkmodel.exchange import credits

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_every_tool_has_a_reference():
    assert set(credits.TOOLS) <= set(credits.REFERENCES)


def test_credit_names_repository_and_publication():
    assert credits.credit("libroadrunner") == (
        "[libRoadRunner](https://github.com/sys-bio/roadrunner) "
        "([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770))")
    assert credits.credit("h5py") == "[h5py](https://github.com/h5py/h5py)"


def test_see_also_links_the_topic_tutorial():
    block = credits.see_also("sbmlsim:fitting")
    assert block.startswith("See Also:\n    - [sbmlsim](")
    assert "[tutorial](https://matthiaskoenig.github.io/sbmlsim/fitting/)" in block


def test_pages_carry_the_tables():
    cite = _read("docs/Documentation/cite.md")
    assert credits.reference_table() in cite
    assert credits.bibliography() in cite
    for name in ("docs/Documentation/standards.md", "THIRD_PARTY.md"):
        text = _read(name)
        assert credits.markdown_table() in text, name
        assert credits.reference_table([k for k in credits.REFERENCES if k not in credits.TOOLS]) in text, name
