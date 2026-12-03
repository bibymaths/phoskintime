#!/usr/bin/env python3
"""Write .zenodo.json from CITATION.cff, so that Zenodo's record and the citation file cannot disagree.

The title, creators, licence, version, keywords and description (the abstract) come from CITATION.cff; the related
identifiers are the repository and the documentation. Run after changing CITATION.cff:
    pixi run build-zenodo
tools/check_release.py verifies that the two files agree.
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def zenodo_from_cff(cff: Path) -> dict:
    """The Zenodo metadata of a CITATION.cff.

    Args:
        cff (Path): The CITATION.cff file.

    Returns:
        dict: The content of .zenodo.json.
    """
    c = yaml.safe_load(Path(cff).read_text(encoding="utf-8"))
    creators = []
    for a in c["authors"]:
        entry = {"name": f"{a['family-names']}, {a['given-names']}"}
        if a.get("orcid"):
            entry["orcid"] = a["orcid"].rsplit("/", 1)[-1]
        creators.append(entry)
    related = []
    if c.get("repository-code"):
        related.append({"relation": "isSupplementTo", "identifier": c["repository-code"],
                        "resource_type": "software", "scheme": "url"})
    if c.get("url"):
        related.append({"relation": "isDocumentedBy", "identifier": c["url"],
                        "resource_type": "publication-softwaredocumentation", "scheme": "url"})
    return {
        "title": c["title"],
        "description": " ".join(str(c.get("abstract", "")).split()),
        "upload_type": "software",
        "version": str(c["version"]),
        "access_right": "open",
        "license": c["license"],
        "language": "eng",
        "creators": creators,
        "keywords": list(c.get("keywords", [])),
        "related_identifiers": related,
    }


def main() -> int:
    """Write ROOT/.zenodo.json."""
    out = ROOT / ".zenodo.json"
    out.write_text(json.dumps(zenodo_from_cff(ROOT / "CITATION.cff"), indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
