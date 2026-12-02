<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/phoskintime/global/docs/assets/brand/wordmark-dark.svg">
    <img alt="PhosKinTime: signalling and gene-regulation network dynamics" src="https://raw.githubusercontent.com/bibymaths/phoskintime/global/docs/assets/brand/wordmark-light.svg" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/bibymaths/phoskintime/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/bibymaths/phoskintime?sort=semver&include_prereleases"></a>
  <a href="https://github.com/bibymaths/phoskintime/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/bibymaths/phoskintime/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/phoskintime/actions/workflows/publish.yml"><img alt="Release workflow" src="https://github.com/bibymaths/phoskintime/actions/workflows/publish.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/phoskintime/actions/workflows/deploy-docs.yml"><img alt="Docs workflow" src="https://github.com/bibymaths/phoskintime/actions/workflows/deploy-docs.yml/badge.svg"></a>
  <a href="https://bibymaths.github.io/phoskintime/"><img alt="Documentation" src="https://img.shields.io/badge/docs-bibymaths.github.io%2Fphoskintime-1f2a44"></a>
  <a href="https://pixi.sh"><img alt="Pixi" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json"></a>
  <img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-3a8fd6">
  <a href="https://github.com/bibymaths/phoskintime/blob/global/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-c4692f"></a>
  <a href="https://doi.org/10.5281/zenodo.15351017"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.15351017.svg"></a>
</p>

# PhosKinTime

**Documentation:** <https://bibymaths.github.io/phoskintime/> · [Changelog](CHANGELOG.md) ·
[Known issues](KNOWN_ISSUES.md) · [Roadmap](ROADMAP.md) · [Cite](CITATION.cff) · [Security](SECURITY.md) ·
[Terms of use](TERMS_OF_USE.md)

> [!IMPORTANT]
> **Under active development.** PhosKinTime is being fixed, tested and validated. Interfaces, configuration defaults
> and results may change between releases, and results of earlier versions may not be reproducible with the current
> defaults. Open issues are in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

PhosKinTime models phosphoproteomics, proteomics and transcriptomics time series with one coupled ODE system, the
**network model**: kinases drive the phosphorylation of their substrate sites, and transcription factors regulate the
mRNA of their targets. Four mechanisms of multisite phosphorylation are available: distributive (sites independent),
sequential, combinatorial (every subset of sites a state) and saturation (saturating kinetics). Each mechanism is a
file in `models/` (reactions and rate laws; a run may name its own, e.g. another PTM type). PhosKinTime builds an SBML
model of the network from it and fits it as a PEtab problem in sbmlsim (or AMICI with pyPESTO), with multistart
optimization, data-only profile likelihoods, an optional log fold-change likelihood and an optional Laplace or MCMC
(zeus) posterior. The kinase–site and TF–target weights come from the separate
tools [KinOpt](https://github.com/bibymaths/KinOpt) and [TFOpt](https://github.com/bibymaths/TFOpt); PhosKinTime reads
their result workbooks ([External tools](https://bibymaths.github.io/phoskintime/Documentation/external_tools.html)).

## Install and run

From a clone of the repository, with [Pixi](https://pixi.sh) (Python 3.14; linux-64, osx-64 and osx-arm64 with macOS >= 15):

```bash
git clone https://github.com/bibymaths/phoskintime.git && cd phoskintime
pixi install
pixi run phoskintime example my-project                       # a synthetic example project (invented curves)
pixi run phoskintime validate --conf my-project/config.toml   # what a run would read, checked without fitting
pixi run phoskintime run --conf my-project/config.toml        # one network-model run
```

PhosKinTime is used three ways:

- **Command line** `phoskintime`: `example`, `validate`, `run`, `bundle create|verify|inspect`, `analyze <name>`
  (summary, profiles, design, insights, temporal, …), `export sbml|petab`, `prep`, `clean`
  ([Command line](https://bibymaths.github.io/phoskintime/Documentation/cli.html)).
- **The app** `pixi run app`: a guided app in the browser (local only) to set up and validate a project, run and
  monitor the model, browse runs, run the analyses and download the run bundle
  ([The PhosKinTime app](https://bibymaths.github.io/phoskintime/Documentation/app.html)).
- **The library** `from networkmodel import api`: `validate_inputs`, `run`, `read_results`, `make_bundle`,
  `check_bundle` ([Library](https://bibymaths.github.io/phoskintime/Documentation/library.html)).

A run reads a `config.toml` (`[networkmodel]`: the kinase network, the TF network, the MS table with protein and
phosphosite rows, the RNA table, and the KinOpt and TFOpt workbooks) and writes its run folder: fitted parameters
with identifiability labels, predictions, residuals, multistart and profile records, `metadata.json` with the
provenance of code and inputs, and the **run bundle** `<run>/<run name>.pkt.zip`: typed Parquet tables, provenance
and checksums in a published, versioned format ([Run bundle](https://bibymaths.github.io/phoskintime/Documentation/bundle.html),
`contracts/phoskintime/1.0`). Plots and interactive views of a run are in
[PhosKinTime-Vis](https://github.com/bibymaths/phoskintime-vis), which reads the bundle.

## Design principle

PhosKinTime is meant to be agnostic to data, disease and condition. Its core is the models, the solver and the
optimiser. Every study-specific fact (files, identifiers, time points, value kind, reference, conditions) is meant to
enter through the inputs, never as a constant in the code (KNOWN_ISSUES N37; the S7 input refactor on the
[roadmap](ROADMAP.md)).

## Known limitations

Known scientific and modelling issues that are not yet fixed are listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

**Input weights (KNOWN_ISSUES N38, T6).** KinOpt workbooks written before KinOpt 0.11.0 build each kinase's activity
from another protein's series (KinOpt defect K1), so every α and β in them is suspect; use workbooks of KinOpt 0.11.0
or later and TFOpt 0.2.0 or later.

Parameter values of the network model are reported as estimates only when profile likelihoods show that the data bound them on both sides (label "estimate (two-sided)"). Profiles are data-only: the prior is off for the reference optimum (a refit from the fitted values) and for every profile refit; the grid is log-spaced in physical units around the data-only optimum out to both bounds; only converged refits count, and a side with fewer than two of them is "not assessed"; a side is bounded when the data-only objective rises by at least χ²(1, 0.95)·f_ref/n_eff (n_eff = number of residuals). Under the default data term (a sum of modality MSEs) this threshold is approximate (KNOWN_ISSUES N6); with `observation_model = "log_fc_gaussian"` (v0.7.0, the −log likelihood of ln fold changes with per-modality σ) it is the exact likelihood-ratio threshold χ²(1, 0.95)/2 nats, and `profile_method = "continuation"` adds warm starts and an envelope check to the profile refits (KNOWN_ISSUES N30; see the v0.7.0 options page). Usable profile refits are converged (KKT ≤ 1e-6) or near-converged (≤ 1e-5, the objective noise level); labels resting on near-converged points end in "(approximate: near-converged)". The data-only reference is the best usable refit from the fitted values and the best kept multistart solutions. parameter_status.csv also gives value_fit (the fitted value), value_data_only (the data-only optimum), the profile interval (profile_lower, profile_upper: where the data-only objective crosses the threshold; a flat side extends to its bound) and fit_inside_interval; a fitted value outside its interval is marked "fitted value set by the prior" and is not a point estimate. If a profile point beats the data-only reference by more than 1e-5, the reference is refitted from that point and all profiles are recomputed (at most three rounds); parameters still beaten afterwards are "not assessed (reference unstable)". Every fitted value is listed in `parameter_status.csv` (and in metadata.json `parameter_status`) with its label: "upper limit only", "lower limit only" or "not identifiable (flat)" from a profile; "not assessed" when no profile was run; "below / above resolvable rate" when it sits at a bound set by the sampling design; "not identifiable: no data influence" when the network gives it no effect on the data. Values with any of these labels are model settings that reproduce the fit, not measurements. On the ABL2 subnetwork, 1 to 2 of 15 to 16 interior parameters per model are two-sided estimates (KNOWN_ISSUES N27).

## Development

```bash
pixi run -e dev test            # unit tests (synthetic inputs, no data needed)
pixi run check-import
pixi run -e dev test-notebooks  # executes the tutorial notebooks (notebooks/NN_*.ipynb)
pixi run -e docs docs-build     # documentation (Zensical, zensical.toml); executes the tutorials first
pixi run build-contract         # publish the run-bundle contract and regenerate its docs table
pixi run build-brand            # regenerate the logo and wordmarks
```

Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). AMICI/pyPESTO cross-validation of the exported PEtab problems has
its own environment: [validation/petab](validation/petab/README.md).

## Citation

Cite PhosKinTime with the metadata in [CITATION.cff](CITATION.cff):
[doi:10.5281/zenodo.15351017](https://doi.org/10.5281/zenodo.15351017).

## License

Code: BSD-3-Clause, see [LICENSE](LICENSE). Documentation: CC BY 4.0, see [LICENSE-docs.md](LICENSE-docs.md);
third-party material: [THIRD_PARTY.md](THIRD_PARTY.md). Research use and no warranty: [TERMS_OF_USE.md](TERMS_OF_USE.md). Reporting
vulnerabilities: [SECURITY.md](SECURITY.md).

---

**AI use:** code-by-intent ([doi:10.5281/zenodo.24626373](https://doi.org/10.5281/zenodo.24626373)).

The SBML ecosystem (libSBML, libroadrunner, sbmlsim, PEtab, AMICI and pyPESTO), SciPy and experimental researchers inspired me to build an open-source framework to study post-translational modifications (PTMs) at the cellular level: models written as plain mechanism files, exchanged as standard SBML and PEtab, and fitted with tools the community already trusts.
