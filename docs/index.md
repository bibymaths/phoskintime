---
hide:
  - toc
---

<img class="only-light hero-image" src="assets/brand/wordmark-light.svg" alt="PhosKinTime">
<img class="only-dark hero-image" src="assets/brand/wordmark-dark.svg" alt="PhosKinTime">

# PhosKinTime Documentation

PhosKinTime models phosphoproteomics, proteomics and transcriptomics time series with one coupled ODE system: kinases
drive the phosphorylation of their substrate sites, and transcription factors regulate the mRNA of their targets
(the **network model**, `networkmodel/`). The model starts from a mechanism file (`models/*.toml`): PhosKinTime builds
an SBML model of the network from it and fits it as a PEtab problem in sbmlsim (or AMICI with pyPESTO), with multistart
optimization, data-only profile likelihoods, and an optional Laplace or MCMC posterior. The kinase-site and TF-target weights come from the separate tools KinOpt and TFOpt.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15351017.svg)](https://doi.org/10.5281/zenodo.15351017)

## Three ways to use it

| | |
|---|---|
| [Command line](Documentation/cli.md) | `pixi run phoskintime example my-project`, `validate`, `run`, `bundle`, `analyze`, `export` |
| [The PhosKinTime app](Documentation/app.md) | `pixi run app`: set up and validate a project, run and monitor the model, browse runs, run the analyses, download the bundle (local, in the browser) |
| [Library](Documentation/library.md) | `from networkmodel import api`: `validate_inputs`, `run`, `read_results`, `make_bundle`, `check_bundle` |

```bash
pixi install
pixi run phoskintime example my-project
pixi run phoskintime validate --conf my-project/config.toml
pixi run phoskintime run --conf my-project/config.toml
```

Every run ends by writing its [run bundle](Documentation/bundle.md) (`<run>/<run name>.pkt.zip`): typed tables,
provenance and checksums in a published, versioned format. Plots and interactive views of a run are in
[PhosKinTime-Vis](https://github.com/bibymaths/phoskintime-vis), which reads the bundle.

The [tutorials](tutorials/index.md) (00–11) go through the network model step by step on the synthetic example, in
the structure of the KinOpt and TFOpt tutorial series, and say where each step takes its inputs from those tools. Known scientific limitations
are listed in [KNOWN_ISSUES.md](https://github.com/bibymaths/phoskintime/blob/global/KNOWN_ISSUES.md).

## KinOpt and TFOpt (standalone tools)

KinOpt (kinase-phosphosite optimization) and TFOpt (TF-mRNA optimization) were part of this repository and are now
separate tools. PhosKinTime does not run them. It reads their result workbooks (`kinopt_results.xlsx`,
`tfopt_results.xlsx`) through the file contract in `common/external_results.py`.

- **KinOpt**: <https://github.com/bibymaths/KinOpt> ([doi:10.5281/zenodo.24676890](https://doi.org/10.5281/zenodo.24676890));
  PhosKinTime v0.7.0 reads workbooks of KinOpt 0.11.0 or later (KNOWN_ISSUES N38).
- **TFOpt**: <https://github.com/bibymaths/TFOpt> ([doi:10.5281/zenodo.24690567](https://doi.org/10.5281/zenodo.24690567));
  workbooks of TFOpt 0.2.0. TFOpt was originally implemented by Julius Normann and has been modified and optimized by
  Abhinav Mishra.

See [External tools](Documentation/external_tools.md) for how PhosKinTime uses these result files.

The `kinopt/` and `tfopt/` code was last included in PhosKinTime at commit `6eb04fa`.

---

**AI use:** code-by-intent ([doi:10.5281/zenodo.24626373](https://doi.org/10.5281/zenodo.24626373)).

The SBML ecosystem (libSBML, libroadrunner, sbmlsim, PEtab, AMICI and pyPESTO), SciPy and experimental researchers inspired me to build an open-source framework to study post-translational modifications (PTMs) at the cellular level: models written as plain mechanism files, exchanged as standard SBML and PEtab, and fitted with tools the community already trusts.
