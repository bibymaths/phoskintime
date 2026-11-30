# PEtab / pyPESTO / AMICI validation environment

Separate pixi environment (own `pixi.toml` and `pixi.lock`) for the independent PEtab cross-check of PhosKinTime
(T1.5, next phase). Approved by the owner (Phase MX DECISIONS_M2, "Dependencies"); the repository's main
`pixi.toml` / `pixi.lock` are not touched.

```bash
pixi install --manifest-path validation/petab/pixi.toml      # AMICI builds its C++ extension (compilers, SWIG,
pixi run --manifest-path validation/petab/pixi.toml smoke    # CBLAS from conda-forge)
```

AMICI, pyPESTO and PEtab are not on conda-forge for this platform/version set; they come from PyPI, pinned below.

| package | version | licence (from the installed package metadata / LICENSE file) |
|---|---|---|
| amici | 1.2.0 | BSD-3-Clause AND LGPL-2.1-or-later (bundled SUNDIALS/SuiteSparse parts) |
| pypesto | 0.8.0 | BSD-style (LICENSE, © 2018 Jan Hasenauer) |
| petab | 0.10.0 | MIT |
| fides | 0.8.2 | BSD-3-Clause |
| python-libsbml | 5.21.2 | LGPL |
| numpy / scipy / pandas | 2.5.5 / 1.18.1 / 3.1.1 | BSD-3-Clause (numpy: plus 0BSD, MIT, Zlib, CC0-1.0) |

Python 3.12.16. PEtab 0.10 serves the v1 format from `petab.v1`; AMICI 1.x imports PEtab v1 problems with
`amici.importers.petab.v1.import_petab_problem` and simulates with `amici.sim.sundials.petab.v1.simulate_petab`.

## Smoke test (2026-11-28, `smoke_test.py` → `smoke_test_result.json`)
Toy SBML model A → B (k1·A), observable B, synthetic data from k1 = 0.3: PEtab lint clean; AMICI compiled and
simulated it (status 0; max |y − analytic| = 1.2e-8); pyPESTO (one ScipyOptimizer start, PEtab importer) recovered
k1 = 0.30000000155 (f = −12.4608, equal to AMICI's log-likelihood at the truth). Result: ok.

This environment is not used by PhosKinTime's workflows; it holds only the cross-check tooling. The PhosKinTime
PEtab export and refit (T1.5) are the next phase.
