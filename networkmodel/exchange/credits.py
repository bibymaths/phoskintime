"""The tools of PhosKinTime's SBML ecosystem and how each asks to be cited (owner decision PHASE_FINAL_ADD4, "Credits").

One table, used by the exported models' notes (``sbml_model``), the README of a standards archive (``standards``),
the docs page "Standards and tools" and THIRD_PARTY.md. The release DOIs were checked on Zenodo on 2026-12-02 for the
versions pinned in pyproject.toml; ``cite`` gives the release DOI of the installed version when it is the pinned one,
and the concept DOI (all versions) otherwise.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

#: distribution -> (display name, role, pinned version, release DOI, concept DOI, licence, author/title text)
TOOLS: dict[str, dict[str, str]] = {
    "sbmlutils": {
        "name": "sbmlutils", "role": "SBML model creation (R1)", "version": "0.19.1",
        "doi": "10.5281/zenodo.24630290", "concept": "10.5281/zenodo.597149", "license": "MIT",
        "text": "König, M. (2026). sbmlutils: Python utilities for SBML"},
    "pymetadata": {
        "name": "pymetadata", "role": "annotations, identifiers.org validation, COMBINE archives (R2)",
        "version": "0.9.2", "doi": "10.5281/zenodo.24630578", "concept": "10.5281/zenodo.5308801", "license": "MIT",
        "text": "König, M. (2026). pymetadata are python utilities for working with metadata"},
    "libsbgnpy": {
        "name": "libsbgnpy", "role": "SBGN maps and their validation (R3)", "version": "0.7.3",
        "doi": "10.5281/zenodo.24564255", "concept": "10.5281/zenodo.597155", "license": "MIT",
        "text": "König, M. (2026). libsbgnpy: python library for SBGN"},
    "sbmlode": {
        "name": "sbmlode", "role": "the models' ordinary differential equations (R4)", "version": "0.3.3",
        "doi": "10.5281/zenodo.24499802", "concept": "10.5281/zenodo.23179199", "license": "MIT",
        "text": "König, M. (2026). sbmlode: ordinary differential equations of SBML models"},
    "sbml2cellml": {
        "name": "sbml2cellml", "role": "CellML export (R5)", "version": "0.6.0",
        "doi": "10.5281/zenodo.24485925", "concept": "10.5281/zenodo.22829187", "license": "MIT",
        "text": "König, M. (2026). sbml2cellml: conversion of SBML models to CellML"},
    "sbmlsim": {
        "name": "sbmlsim", "role": "fit, profiles, Laplace posterior, simulation experiments, sensitivity (R6)",
        "version": "0.63.0", "doi": "10.5281/zenodo.24731998", "concept": "10.5281/zenodo.3597770",
        "license": "MIT", "text": "König, M. (2026). sbmlsim: SBML simulation made easy"},
    "sbmlsim-core": {
        "name": "sbmlsim-core", "role": "sbmlsim's simulation engine", "version": "0.58.0", "doi": "",
        "concept": "", "license": "MIT (with bundled components under their own licences)",
        "text": "König, M. sbmlsim-core", "url": "https://github.com/matthiaskoenig/sbmlsim-core (no DOI published)"},
    "libroadrunner": {
        "name": "libRoadRunner", "role": "SBML simulation (CVODE)", "version": "2.12.0.dev757",
        "doi": "10.1093/bioinformatics/btac770", "concept": "", "license": "Apache-2.0",
        "text": "Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM. libRoadRunner 2.0: a high performance SBML "
                "simulation and analysis library. Bioinformatics. 2023;39(1):btac770"},
    "python-libsbml": {
        "name": "libSBML", "role": "SBML reading, writing and consistency checks", "version": "5.21.2",
        "doi": "10.5281/zenodo.22812584", "concept": "10.5281/zenodo.3975546", "license": "LGPL-2.1-or-later",
        "text": "Bergmann F, Hucka M, Beber ME, et al. python-libsbml"},
    "libcellml": {
        "name": "libCellML", "role": "CellML validation", "version": "0.7.2",
        "doi": "10.5281/zenodo.23490502", "concept": "10.5281/zenodo.6975548", "license": "Apache-2.0",
        "text": "libCellML Contributors. libCellML"},
}


def installed(dist: str) -> str:
    """Installed version of a distribution, or ``"not installed"``."""
    try:
        return version(dist)
    except PackageNotFoundError:
        return "not installed"


def cite(dist: str) -> str:
    """The citation of a tool: its text, the installed version and the DOI (release DOI of the pinned version, the
    concept DOI alongside)."""
    t = TOOLS[dist]
    v = installed(dist)
    pinned = v == t["version"]
    parts = [f"{t['text']} (version {v})"]
    if t["doi"] and (pinned or not t["concept"]):
        parts.append(f"https://doi.org/{t['doi']}")
    if t["concept"]:
        parts.append(f"all versions: https://doi.org/{t['concept']}")
    if t.get("url"):
        parts.append(t["url"])
    return ". ".join(parts) + "."


def markdown_table() -> str:
    """The tools as a Markdown table (tool, version, role, licence, citation)."""
    lines = ["| tool | version | role in PhosKinTime | licence | citation |", "|---|---|---|---|---|"]
    for dist, t in TOOLS.items():
        lines.append(f"| {t['name']} | {t['version']} | {t['role']} | {t['license']} | {cite(dist)} |")
    return "\n".join(lines)
