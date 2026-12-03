# Sensitivity Analysis

The network model's sensitivity analysis (`phoskintime/networkmodel/sensitivity.py`) uses Morris elementary effects (SALib) to
rank the influence of the global model's parameters on the simulated trajectories. (The per-protein protwise
sensitivity analysis was removed with protwise in v0.7.0.)

Two further analyses run in sbmlsim on the run's SBML model ([Standards and tools](../standards.md)): the temporal
Sobol indices of every protein (`phoskintime analyze temporal`) and the global sensitivity of the standards archive
(`phoskintime export standards`).

---

## `phoskintime/networkmodel/sensitivity.py` — Global Sensitivity

### Overview

This module performs trajectory-based perturbation sensitivity analysis for the global coupled ODE model.

- **Elementary Effects (Morris method):** Perturbs each parameter independently across a grid of levels.
- **Parallel simulation:** Each perturbed trajectory is simulated using the full coupled ODE system.
- **Output:**
  - CSV file with per-parameter sensitivity indices (μ\* and σ)
  - Perturbation cloud visualizations showing parameter influence on the full trajectory

The sensitivity metric (how the trajectory is collapsed to a scalar) is controlled by
`sensitivity_metric` in `config.toml` (`total_signal`, `mean`, `variance`, `l2_norm`).

### Configuration (in `config.toml`)

```toml
[networkmodel]
sensitivity_analysis      = true
sensitivity_perturbation  = 0.05
sensitivity_trajectories  = 100
sensitivity_levels        = 40
sensitivity_top_curves    = 20
sensitivity_metric        = "total_signal"
```

### Invocation

Runs automatically after optimization if `sensitivity_analysis = true` in `config.toml`:

```bash
pixi run phoskintime run --conf configs/config.toml
```

Or triggered from `phoskintime/networkmodel/runner.py` directly.
