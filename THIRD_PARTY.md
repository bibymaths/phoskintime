# Third-party material

PhosKinTime itself is licensed under BSD-3-Clause ([`LICENSE`](LICENSE)); its documentation under CC BY 4.0
([`LICENSE-docs.md`](LICENSE-docs.md)). This file lists material from others that is part of, or used by, this
repository. Python libraries that PhosKinTime imports are installed from their own distributions (see `pixi.lock` and
`pyproject.toml`) and are not redistributed here.

## phoskintime-vis design tokens (the app)

`networkmodel/app/static/app.css` contains the design tokens and base styles of phoskintime-vis (`src/app.css`), via
the apps of TFOpt and KinOpt, and the app's layout follows phoskintime-vis's top bar and sidebar. phoskintime-vis is
Copyright (c) 2026, BioVisForge, licensed under BSD-3-Clause (same terms as PhosKinTime's [`LICENSE`](LICENSE):
redistribution with the copyright notice, the conditions and the disclaimer; no endorsement by the copyright holder's
name).

## SBML ecosystem (imported, not redistributed)

PhosKinTime describes, simulates and fits its models with these libraries ([Standards and tools](docs/Documentation/standards.md)).
They are installed from their own distributions. Each asks to be cited as follows; the table is
`networkmodel/exchange/credits.py`, and the release DOIs were checked on Zenodo for the pinned versions.

| tool | version | role in PhosKinTime | licence | citation |
|---|---|---|---|---|
| sbmlutils | 0.19.1 | SBML model creation (R1) | MIT | König, M. (2026). sbmlutils: Python utilities for SBML (version 0.19.1). https://doi.org/10.5281/zenodo.24630290. all versions: https://doi.org/10.5281/zenodo.597149. |
| pymetadata | 0.9.2 | annotations, identifiers.org validation, COMBINE archives (R2) | MIT | König, M. (2026). pymetadata are python utilities for working with metadata (version 0.9.2). https://doi.org/10.5281/zenodo.24630578. all versions: https://doi.org/10.5281/zenodo.5308801. |
| libsbgnpy | 0.7.3 | SBGN maps and their validation (R3) | MIT | König, M. (2026). libsbgnpy: python library for SBGN (version 0.7.3). https://doi.org/10.5281/zenodo.24564255. all versions: https://doi.org/10.5281/zenodo.597155. |
| sbmlode | 0.3.3 | the models' ordinary differential equations (R4) | MIT | König, M. (2026). sbmlode: ordinary differential equations of SBML models (version 0.3.3). https://doi.org/10.5281/zenodo.24499802. all versions: https://doi.org/10.5281/zenodo.23179199. |
| sbml2cellml | 0.6.0 | CellML export (R5) | MIT | König, M. (2026). sbml2cellml: conversion of SBML models to CellML (version 0.6.0). https://doi.org/10.5281/zenodo.24485925. all versions: https://doi.org/10.5281/zenodo.22829187. |
| sbmlsim | 0.63.0 | fit, profiles, Laplace posterior, simulation experiments, sensitivity (R6) | MIT | König, M. (2026). sbmlsim: SBML simulation made easy (version 0.63.0). https://doi.org/10.5281/zenodo.24731998. all versions: https://doi.org/10.5281/zenodo.3597770. |
| sbmlsim-core | 0.58.0 | sbmlsim's simulation engine | MIT (with bundled components under their own licences) | König, M. sbmlsim-core (version 0.58.0). https://github.com/matthiaskoenig/sbmlsim-core (no DOI published). |
| libRoadRunner | 2.12.0.dev757 | SBML simulation (CVODE) | Apache-2.0 | Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM. libRoadRunner 2.0: a high performance SBML simulation and analysis library. Bioinformatics. 2023;39(1):btac770 (version 2.12.0.dev757). https://doi.org/10.1093/bioinformatics/btac770. |
| libSBML | 5.21.2 | SBML reading, writing and consistency checks | LGPL-2.1-or-later | Bergmann F, Hucka M, Beber ME, et al. python-libsbml (version 5.21.2). https://doi.org/10.5281/zenodo.22812584. all versions: https://doi.org/10.5281/zenodo.3975546. |
| libCellML | 0.7.2 | CellML validation | Apache-2.0 | libCellML Contributors. libCellML (version 0.7.2). https://doi.org/10.5281/zenodo.23490502. all versions: https://doi.org/10.5281/zenodo.6975548. |

## Documentation site (loaded from a CDN, not distributed)

| Library | Version | License | Used for |
|---|---|---|---|
| KaTeX | 0.16.0 | MIT | Mathematics in the documentation |
| Mermaid | 10 | MIT | Diagrams in the documentation |

The site is built with Zensical (MIT), mkdocstrings and pymdown-extensions (build tools). The published site contains
the Zensical theme's assets, including the Lucide icons (ISC) and Font Awesome Free icons (icons CC BY 4.0, fonts SIL
OFL 1.1, code MIT), under their own licenses as noted in the site files.

## Inputs and data

The repository contains no measured data. The example project (`phoskintime example`) writes invented curves; the
KinOpt and TFOpt workbooks it reads are produced by KinOpt and TFOpt (BSD-3-Clause, separate repositories).
