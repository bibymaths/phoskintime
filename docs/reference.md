# API Reference

## Data Standardization & Cleanup

::: processing.cleanup 

## Optimization Results Mapping

::: processing.map

## Configuration, logging and utilities

::: config.cli
::: config.constants
::: config.logconf
::: common.utils.display
::: common.utils.tables

## Global ODE Model

### Core Data Structures & Topology

::: networkmodel.network
::: networkmodel.BuildMatrix
::: networkmodel.params

### Configuration & Data Loading

::: networkmodel.config
::: networkmodel.io

### Mechanism files and the SBML model

::: networkmodel.mechanism
::: networkmodel.simulate_sbml
::: networkmodel.exchange.sbml_model
::: networkmodel.kinase_drive

### Simulation and initial state

::: networkmodel.simulate
::: networkmodel.SteadyStateAnalysis
::: networkmodel.InitialConditions
::: networkmodel.baselines

### Numba kernels

::: networkmodel.models
::: networkmodel.TimeBucket

### Problem, objective and fit

::: networkmodel.problem
::: networkmodel.objective_np
::: networkmodel.backend
::: networkmodel.noise
::: networkmodel.parameterisation
::: networkmodel.PosteriorObjective
::: networkmodel.fit_sbmlsim
::: networkmodel.fit_pypesto
::: networkmodel.runner

### Analysis & Visualization

::: networkmodel.sensitivity
::: networkmodel.export
::: networkmodel.mode_outputs

### Utilities

::: networkmodel.utils
::: networkmodel.cache

## Library, bundle, analyses and exports

::: networkmodel.api
::: networkmodel.example
::: common.bundle.build
::: common.bundle.contract
::: common.bundle.synthetic
::: networkmodel.analysis
::: networkmodel.exchange
::: networkmodel.exchange.sbml
::: networkmodel.exchange.petab

## External tools: exchange standards, experiments and analyses

::: networkmodel.exchange.credits
::: networkmodel.exchange.combine
::: networkmodel.exchange.sbgn
::: networkmodel.exchange.cellml
::: networkmodel.exchange.experiments
::: networkmodel.exchange.standards
::: networkmodel.sim.model
::: networkmodel.sim.experiments
::: networkmodel.sim.run
::: networkmodel.sim.web
::: networkmodel.sim.conformance
::: networkmodel.profile_walk
::: networkmodel.analysis.temporal_sensitivity
::: networkmodel.analysis.posterior_ensemble
::: networkmodel.analysis.mechanistic_insights
::: networkmodel.analysis.curve_similarity
::: networkmodel.analysis.kinopt_ensemble
::: networkmodel.analysis.export_subnetworks
::: common.frechet.distance

## Options, profiles and the posterior (v0.7.0)

::: networkmodel.options
::: networkmodel.run_settings
::: networkmodel.sections
::: networkmodel.priors
::: networkmodel.tf_orphans
::: networkmodel.profiles_sbmlsim
::: networkmodel.posterior_sbmlsim
::: networkmodel.posterior_zeus
::: networkmodel.empirical_bayes
::: networkmodel.empirical_bayes_sbmlsim
::: networkmodel.sensitivity_matrix
::: networkmodel.experiment_design
::: networkmodel.time_resolved
::: common.external_results
::: common.results
