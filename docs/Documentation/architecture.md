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
        K["networkmodel/BayesianInference.py\n(+ ProfileWorker.py, PosteriorWorker.py)\n• ThreadPoolExecutor multistart\n• profiles and posterior helpers"]
        L["networkmodel/sensitivity.py\n• trajectory-based perturbation"]
        N["networkmodel/export.py / analysis.py / dashboard_app.py\n• tables\n• plots\n• Streamlit visualization"]
    end

    subgraph scripts_box ["Post-Processing Scripts (scripts/analysis/)"]
        M["analyze_tf_kin_counts\ncurve_similarity\nexport_subnetworks\nmechanistic_insights\ntemporal_sensitivity"]
    end

    A --> prep
    prep --> D
    prep --> H
    D --> H
    H --> I
    I --> J
    H --> K
    K --> J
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
| `dashboard/` | Unified Streamlit dashboard (`pixi run dashboard`) |
| `scripts/` | Stand-alone post-processing and analysis utilities |


---

## Which tool for which goal

| Goal | Use |
|---|---|
| Fit kinase → phosphosite contributions | External KinOpt tool ([External tools](external_tools.md)) |
| Fit TF → mRNA regulation | External TFOpt tool ([External tools](external_tools.md)) |
| System-level network simulation | `networkmodel` (requires KinOpt/TFOpt result workbooks) |
| Sensitivity of global coupled model parameters | `networkmodel/sensitivity.py` |
| Interactive exploration of results | Unified dashboard (`pixi run dashboard`); legacy networkmodel dashboard (`pixi run network-dashboard`) |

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
├── global_model/       Compatibility shim for old pickled dashboard bundles
├── dashboard/          Unified Streamlit dashboard
├── scripts/            Stand-alone analysis, export, figure and app scripts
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
