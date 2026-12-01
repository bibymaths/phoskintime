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
