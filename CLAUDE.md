# CLAUDE.md

Guidance for contributors and coding agents working in this repository.

## Layout

Library packages live at the repository root (no `src/`).

- `common/` – shared code: result-directory contract (`results.py`), KinOpt/TFOpt file contract (`external_results.py`), Fréchet distance, table/LaTeX utilities.
- `config/` – the `phoskintime` command line (`config/cli.py`, typer: `example`, `validate`, `run`, `bundle`, `analyze`, `export`, `app`, `prep`, `clean`), paths (`constants.py`), logging setup.
- `config_loader.py`, `config.toml` – networkmodel config loader and the single config file for all workflows.
- `processing/` – preprocessing and mapping (`pixi run prep`).
- `models/` – mechanism files: the reactions and rate laws of each model family (`networkmodel/mechanism.py`).
- `networkmodel/` – global network model: SBML model, PEtab fit (sbmlsim, pyPESTO), profiles, posterior
  (`pixi run phoskintime run`); also the
  library interface (`api.py`), the example project (`example.py`), post-run analyses (`analysis/`,
  `phoskintime analyze`), SBML/PEtab exports (`exchange/`, `phoskintime export`) and the guided app (`app/`,
  `phoskintime app`).
- `networkpruning/` – network pruning.
- `common/bundle/` – the run bundle (`phoskintime bundle`); its contract is published to `contracts/phoskintime/`
  by `pixi run build-contract` (never edit the published copies by hand).
- `tools/` – developer tools (`build_contract.py`, `build_brand.py`, `build_tutorials.py`, `check_release.py`, `cbc_dec_26.py`).
- `docs/provenance/egfr_cbc2026/` – EGFR inference and CBC 2026 poster scripts, kept unchanged as provenance (not
  entry points).
- `notebooks/` – the tutorial notebooks `NN_*.ipynb` (00–11), rendered into the docs by `tools/build_tutorials.py`.
- `tests/` – pytest suite.
- `docs/` – documentation sources (zensical, configured by `zensical.toml`).
- `__init__.py`, `__main__.py` at the root keep the legacy `python phoskintime <cmd>` entry working.

`data/` and `results*/` are git-ignored; raw data is not in the repository.

## Import convention

- Import library code by its top-level name: `networkmodel`, `networkpruning`,
  `config`, `config_loader`, `common`, `processing`.
- Never `import phoskintime.*`, never set `PYTHONPATH=.:..`, and never depend on the
  checkout folder's name.
- pixi puts the repository root on the path: `[activation.env] PYTHONPATH = "$PIXI_PROJECT_ROOT"`
  in `pixi.toml`. This applies to `pixi run`, `pixi shell` and `.envrc` (direnv).
- Modules do not manipulate `sys.path`; run them through pixi.
- Notebooks are the exception: their setup cell keeps `sys.path.insert(0, str(REPO_ROOT))`,
  because a Jupyter kernel started outside pixi does not get the activation environment.

## Commands

| Task | Command |
|---|---|
| Unit tests | `pixi run -e dev test` |
| Tests with coverage | `pixi run -e dev test-cov` |
| Notebook tests (executes notebooks) | `pixi run -e dev test-notebooks` |
| Import smoke test | `pixi run check-import` |
| Build docs | `pixi run -e docs docs-build` |
| Serve docs locally | `pixi run -e docs docs-serve` |
| CLI | `pixi run phoskintime --help` |
| App | `pixi run app` |
| Run bundle | `pixi run phoskintime bundle create|verify|inspect ...` |

pytest configuration lives in `pyproject.toml`. `pixi.toml` is the environment manifest;
`pyproject.toml` holds project metadata and tool configuration only.

The protein-wise model (`protwise`) and the `model` / `all` commands were removed in v0.7.0 (owner decision,
2026-11-30). The CLI has `prep`, `networkmodel` and `clean`; KinOpt and TFOpt are not run here.

## Hard rules

1. **Scientific code is owner-only.** Do not change numerical or scientific code, ODE
   right-hand sides, objectives/loss functions, likelihoods or priors, bounds, state or
   parameter order, units, tolerances, dtypes, random seeds, or any value in `config.toml`
   without the owner's explicit approval. Report the issue instead (see `KNOWN_ISSUES.md`).
2. **Never edit `CITATION.cff` or `LICENSE`.**
3. **KinOpt and TFOpt are external.** Do not add their code back, import them, or install
   them here. PhosKinTime's only interface to them is the result-workbook file contract in
   `common/external_results.py`; change it only together with the External tools page.
4. **No history rewrites**, force-pushes or tag changes.
5. **Do not run full workflows on real data in automated sessions** (prep, model,
   networkmodel, the analyses, or notebook execution). Unit tests and static checks are fine.
6. Do not move a file and edit its content in the same commit.

CI (`.github/workflows/tests.yml`) runs on pushes to `main` and on pull requests. Pushes to
the `global` branch do not trigger it, so run the tests locally before pushing there.

## Pointers

- `KNOWN_ISSUES.md` (repository root) – known issues, including scientific ones that need
  the owner's decision, and a section "Applies to KinOpt/TFOpt".
- `docs/Documentation/external_tools.md` – the External tools page: KinOpt/TFOpt file
  contract, config keys, errors.
- `docs/result_directory_contract.md` – layout of workflow result directories.
- `CONTRIBUTING.md` – contribution workflow.
