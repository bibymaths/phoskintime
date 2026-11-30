<div align="center">
  <img src="docs/assets/images/16_9/dark.png" alt="PhosKinTime Logo">

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15351017.svg)](https://doi.org/10.5281/zenodo.15351017)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![JAX](https://img.shields.io/badge/JAX-accelerated-orange.svg)
![Coverage](docs/assets/coverage.svg)

</div> 


> [!IMPORTANT]
> **Under active development.** PhosKinTime is currently being fixed, tested and validated.
> Interfaces, configuration defaults and results may change between releases, and results
> from earlier versions may not be reproducible with the current defaults.
> Open issues are tracked in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

--- 

> 💡 **PhosKinTime** is an ODE-based modeling framework for analyzing phosphorylation dynamics over time. It integrates
> parameter estimation, sensitivity analysis, steady-state computation, and visualization tools to help researchers
> explore kinase-substrate interactions in a temporal context.

---

## [Documentation](https://bibymaths.github.io/phoskintime/)

---

## The Problem: Phosphorylation Cascades

In cellular signaling pathways, a series of proteins are phosphorylated in an activation cascade that drives cellular
responses. Understanding these post-translational modifications is critical.

![Phosphorylation Cascade Concept](docs/assets/images/phoskintime_problem.png)

---

## Workflow

![PhosKinTime Workflow](docs/assets/images/phoskintime_workflow.png)


---

<details>
<summary>Acknowledgements (Click to expand)</summary>

This project began from my master's thesis work in the Theoretical Biophysics group, now
the [Klipp-Linding Lab](https://rumo.biologie.hu-berlin.de/tbp/index.php/en/), at Humboldt-Universität zu Berlin. The
submitted thesis focused on `kinopt`, while related components of the broader modelling framework were developed in
parallel during that period and continued afterwards.

The implemented version of `kinopt` was developed as the core thesis-stage component and now lives in the standalone
KinOpt repository. The `tfopt` and `protwise`
components were developed by me during the same broader project period and subsequent continuation of the work. The
`networkmodel` component was later designed and implemented independently after that period as an extension of the
original modelling framework.

The initial distributive, successive, and combinatorial ODE formulations came from the thesis-stage modelling framework,
while the saturation model was added independently at a later stage as an extension of the system.

The former subpackage `tfopt`, now the standalone TFOpt tool, is an optimized and extended derivative
of [original work](https://github.com/Normann-BPh/Transcription-Optimization) by my
colleague [Julius Normann](https://github.com/Normann-BPh), adapted with permission.

I am grateful to [Ivo Maintz](https://rumo.biologie.hu-berlin.de/tbp/index.php/en/people/54-people/6-staff/60-maintz)
for generous technical support with server access, package experimentation, and computational setup.

</details>

---

## Overview

PhosKinTime uses ordinary differential equations (ODEs) to model phosphorylation kinetics and supports multiple
mechanistic hypotheses, including:

- **Distributive Model:** Phosphorylation events occur independently.
- **Successive Model:** Phosphorylation events occur sequentially.
- **Combinatorial Model:** Phosphorylation events occur in a hypercube lattice manner.
- **Saturation Model:** Phosphorylation dynamics follow saturating kinetics, where phosphorylation rates approach an
  upper limit as kinase input or substrate availability increases.

## Design principle

PhosKinTime is meant to be agnostic to data, disease and condition. Its core is the models, the solver and the
optimiser. Every study-specific fact (files, identifiers, time points, value kind, reference, conditions) is meant to
enter through one canonical input schema, and no dataset-specific constants are to live in the code. The schema and
its loader are planned (KNOWN_ISSUES N37). Today the inputs are read as described in the docs, and the time grids are
set in `config.toml`.

--- 

## KinOpt and TFOpt (standalone tools)

KinOpt (kinase-phosphosite optimization) and TFOpt (TF-mRNA optimization) are separate tools and are not part of this
repository. PhosKinTime does not run them. It reads their result workbooks (`kinopt_results.xlsx`,
`tfopt_results.xlsx`) through the file contract in `common/external_results.py`.

- **KinOpt**: <https://github.com/bibymaths/KinOpt> (no release tagged yet; refer to a commit).
- **TFOpt**: repository not yet public.

See [External tools](docs/Documentation/external_tools.md) for how PhosKinTime uses these result files.

The `kinopt/` and `tfopt/` code was last included in PhosKinTime at commit `6eb04fa`.

---

## Installation

PhosKinTime uses [pixi](https://pixi.sh) to manage its environment. The environment pins Python 3.12 and supports
linux-64, osx-64 and osx-arm64.

```bash
git clone https://github.com/bibymaths/phoskintime.git
cd phoskintime
pixi install          # default environment
pixi install -e dev   # adds pytest, nbmake and Jupyter
```

## Quickstart

Run all commands from the repository root.

```bash
pixi run check-import                      # check that the packages import
pixi run phoskintime --help                # list the CLI commands
pixi run prep                              # preprocessing; writes the processed inputs to data/
pixi run model --conf config.toml          # protein-wise ODE model (protwise)
pixi run networkmodel --conf config.toml   # global coupled network model (networkmodel)
pixi run phoskintime all                   # prep, check KinOpt/TFOpt result files, then model
pixi run dashboard                         # Streamlit dashboard
```

`pixi run phoskintime <command>` runs `python -m config.cli <command>`. The model stages read KinOpt/TFOpt result
workbooks; see [External tools](docs/Documentation/external_tools.md).

`pixi run phoskintime all` needs KinOpt/TFOpt result files: set `psite_excel` and `rna_excel` under `[ode.inputs]` in
`config.toml` first (see [External tools](docs/Documentation/external_tools.md)).

## Repository layout

| Path              | Contents                                                                                    |
|-------------------|---------------------------------------------------------------------------------------------|
| `protwise/`       | Protein-wise ODE models, parameter estimation, steady state, sensitivity, knockout, plots   |
| `networkmodel/`   | Global coupled signaling-GRN model                                                          |
| `networkpruning/` | Network preprocessing and pruning                                                           |
| `processing/`     | Data preprocessing (`pixi run prep`)                                                        |
| `common/`         | Shared utilities and the KinOpt/TFOpt result-file contract (`common/external_results.py`)   |
| `config/`         | CLI (`config/cli.py`) and configuration loading; defaults are in `config.toml`              |
| `dashboard/`      | Streamlit dashboard (`dashboard/app.py`)                                                    |
| `scripts/`        | Stand-alone analysis, export, figure and app scripts                                        |
| `notebooks/`      | Educational notebooks                                                                       |
| `examples/`       | Small runnable examples                                                                     |
| `global_model/`   | Compatibility aliases for old pickled dashboard bundles                                     |
| `tests/`          | Test suite                                                                                  |
| `docs/`           | Documentation sources                                                                       |

`data/` (processed inputs) and `results/` are created locally and are not tracked.

## Tests and coverage

```bash
pixi run -e dev test       # run the test suite
pixi run -e dev test-cov   # run the tests with coverage
```

Test coverage: 70% on 13 core files, 37% overall (all Python files outside `tests/`; measured 2026-11-26). The coverage badge is computed only over the 13 files listed under
`[tool.coverage.report] include` in `pyproject.toml`.

## Known limitations

Known scientific and modelling issues that are not yet fixed are listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

**Input weights (KNOWN_ISSUES N38).** The shipped KinOpt workbook was produced with a KinOpt defect (K1) that builds
each kinase's activity from another protein's series. Every KinOpt α and β is therefore suspect: the network model's
kinase–site weights and its β-based c_k prior centres, and every protwise fit of the `Estimated` curves. Results on
the current inputs are provisional until KinOpt is rerun. The TFOpt workbook has unexplained estimates (T6).

Parameter values of the network model are reported as estimates only when profile likelihoods show that the data bound them on both sides (label "estimate (two-sided)"). Profiles are data-only: the prior is off for the reference optimum (a refit from the fitted values) and for every profile refit; the grid is log-spaced in physical units around the data-only optimum out to both bounds; only converged refits count, and a side with fewer than two of them is "not assessed"; a side is bounded when the data-only objective rises by at least χ²(1, 0.95)·f_ref/n_eff (n_eff = number of residuals). Under the default data term (a sum of modality MSEs) this threshold is approximate (KNOWN_ISSUES N6); with `observation_model = "log_fc_gaussian"` (v0.7.0, the −log likelihood of ln fold changes with per-modality σ) it is the exact likelihood-ratio threshold χ²(1, 0.95)/2 nats, and `profile_method = "continuation"` adds warm starts and an envelope check to the profile refits (KNOWN_ISSUES N30; see the v0.7.0 options page). Usable profile refits are converged (KKT ≤ 1e-6) or near-converged (≤ 1e-5, the objective noise level); labels resting on near-converged points end in "(approximate: near-converged)". The data-only reference is the best usable refit from the fitted values and the best kept multistart solutions. parameter_status.csv also gives value_fit (the fitted value), value_data_only (the data-only optimum), the profile interval (profile_lower, profile_upper: where the data-only objective crosses the threshold; a flat side extends to its bound) and fit_inside_interval; a fitted value outside its interval is marked "fitted value set by the prior" and is not a point estimate. If a profile point beats the data-only reference by more than 1e-5, the reference is refitted from that point and all profiles are recomputed (at most three rounds); parameters still beaten afterwards are "not assessed (reference unstable)". Every fitted value is listed in `parameter_status.csv` (and in metadata.json `parameter_status`) with its label: "upper limit only", "lower limit only" or "not identifiable (flat)" from a profile; "not assessed" when no profile was run; "below / above resolvable rate" when it sits at a bound set by the sampling design; "not identifiable: no data influence" when the network gives it no effect on the data. Values with any of these labels are model settings that reproduce the fit, not measurements. On the ABL2 subnetwork, 1 to 2 of 15 to 16 interior parameters per model are two-sided estimates (KNOWN_ISSUES N27).

---

## Educational notebooks

The repository includes executable educational Jupyter notebooks that demonstrate the core modeling workflows with tiny
deterministic dummy data. They are designed for learning, CI execution, and quick smoke-testing of the current
JAX/JAXopt/Diffrax implementation.

| Notebook                                               | Module                     | What it demonstrates                                                                                                                                                                                                                                      |
|--------------------------------------------------------|----------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `notebooks/03_protwise_educational_workflow.ipynb`     | `phoskintime.protwise`     | Protein-wise ODE modeling with mRNA/protein/phosphosite modalities, mode-aware fitting logic, Diffrax-based ODE solving, JAXopt parameter estimation, multistart ranking, residual plots, and CSV/JSON exports.                                           |
| `notebooks/04_networkmodel_educational_workflow.ipynb` | `phoskintime.networkmodel` | Network-level multimodal data handling, adjacency construction, alpha/beta projection utilities, missing-modality cases, Diffrax/JAX-based solving, local constrained optimization, ranked multistart outputs, mode exports, and network/parameter plots. |

Run the notebooks interactively:

```bash
pixi run -e dev jupyter lab notebooks/
```

---

## License

This package is distributed under the BSD 3-Clause License.  
See the [LICENSE](./LICENSE) file for full details.

---