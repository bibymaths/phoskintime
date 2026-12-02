# Architecture and Data Flow

This page describes the high-level architecture of PhosKinTime and how data flows through the
pipeline from raw experimental inputs to final outputs.

---

## Modeling stack

PhosKinTime has one model, the global network model. (The per-protein `protwise` workflow was removed in v0.7.0.)
KinOpt and TFOpt are separate tools; their result workbooks are inputs to the network model; see
[External tools](external_tools.md).

### Global (network-scale) workflow

Solves a coupled ODE system spanning all genes, proteins, and kinases simultaneously. Calibrated
against multi-omics time series (protein, mRNA, phospho). Uses JAX/JAXopt for deterministic scalar optimization and Diffrax Kvaerno solvers for ODE integration. The objective is mode-aware and includes only available mRNA, protein, and phospho observations.

Packages involved: `processing`, `networkmodel`, `networkpruning`, `common` (including `common/frechet`).

---

## Data Flow Diagram

```mermaid
flowchart TD
    A["Raw Input Data\n(MS_Gaussian, CollecTRI,\nRout_LimmaTable, input2)"]

    subgraph prep ["Preprocessing (processing/)"]
        B["cleanup.py\n• data cleaning\n• proteomics transform\n• error propagation"]
        C["map.py\n• TF-mRNA mapping\n• kinase-phospho mapping\n• Cytoscape export"]
    end

    D["KinOpt / TFOpt result workbooks\n(external tools, read via\ncommon/external_results.py)"]

    subgraph global_wf ["Global Network Workflow"]
        H["networkmodel/runner.py\n• data loading\n• topology assembly\n• orchestration"]
        I["networkmodel/OptimizationProblem.py\n• scalar objective wrapper"]
        J["networkmodel/backend.py\n• Diffrax Kvaerno ODE integration\n• jaxopt.ProjectedGradient\n• JAX float64 numeric path"]
        P["networkmodel/problem.py\n• one problem definition (objective, bounds, prior, noise)\n• model_spec/ written once; every rebuild"]
        K["networkmodel/BayesianInference.py\n(+ ProfileWorker.py, multistart_workers.py)\n• multistart\n• profiles (rebuild through problem.py)"]
        Q["networkmodel/bayes.py, bayes_run.py\n• LK-2 posterior (NUTS)"]
        L["networkmodel/sensitivity.py\n• trajectory-based perturbation"]
        N["networkmodel/export.py, common/bundle\n• tables and plots\n• run bundle (.pkt.zip) for phoskintime-vis"]
    end

    subgraph scripts_box ["Post-run analyses (networkmodel/analysis, phoskintime analyze)"]
        M["summary, profiles, design\ninsights, temporal\ncounts, similarity, subnetworks"]
    end

    A --> prep
    prep --> D
    prep --> H
    D --> H
    H --> P
    P --> I
    I --> J
    H --> K
    K --> P
    H --> Q
    Q --> P
    H --> L
    H --> N
    N --> M
```

---

## Key Package Roles

| Package | Role |
|---|---|
| `processing/` | Raw data cleaning and network mapping |
| `networkmodel/` | Network-scale coupled ODE simulation and calibration |
| `networkpruning/` | Network preprocessing and pruning helpers |
| `common/frechet/` | Discrete Fréchet distance metric (Numba JIT) |
| `common/` | Shared helpers: result-directory provenance (`results.py`), the KinOpt/TFOpt result-file contract (`external_results.py`), utilities (`utils/`) |
| `config/` | CLI, constants, logging, shared configuration helpers |
| `config_loader.py` | Root-level `config.toml` loader (LRU-cached) |
| `networkmodel/analysis/`, `networkmodel/exchange/` | Post-run analyses (`phoskintime analyze`) and SBML/PEtab exports (`phoskintime export`) |
| `networkmodel/app/` | The guided app (`phoskintime app`) |


---

## Which tool for which goal

| Goal | Use |
|---|---|
| Fit kinase → phosphosite contributions | External KinOpt tool ([External tools](external_tools.md)) |
| Fit TF → mRNA regulation | External TFOpt tool ([External tools](external_tools.md)) |
| System-level network simulation | `networkmodel` (requires KinOpt/TFOpt result workbooks) |
| Sensitivity of global coupled model parameters | `networkmodel/sensitivity.py` |
| Plots and interactive exploration of a run | [PhosKinTime-Vis](https://github.com/bibymaths/phoskintime-vis) (reads the run bundle) |

---

## Directory Structure Summary

```
phoskintime/
├── config/             CLI, constants, logging setup
├── config_loader.py    Shared config.toml loader
├── config.toml         Project configuration
├── processing/         Data preprocessing and mapping
├── networkmodel/       Global coupled ODE pipeline
├── networkpruning/     Network preprocessing and pruning
├── common/             Shared helpers (Fréchet distance, result provenance, external result-file contract)
├── contracts/          Published run-bundle contract
├── tools/              Developer tools (contract, brand, entry checks)
├── notebooks/          Tutorial notebooks
├── tests/              Test suite
└── docs/               Documentation sources
```

See also [Repository layout](../repository/layout.md).

---

## Technical Debt Notes

- **Configuration overlap**: `config_loader.py` and `networkmodel/config.py` both expose sections of
  `config.toml`. `networkmodel/config.py` reads the file through `config_loader.load_config_toml()`
  but keeps its own module-level constants.
