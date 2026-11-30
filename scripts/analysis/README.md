# scripts/analysis/

These are the analysis backends behind the dashboard's "Advanced analysis" panel (`dashboard/workflow_panels/analysis.py`). The panel only *builds and shows* the command; it does not run it. Run the commands from the repository root (see [`../README.md`](../README.md)).

| Script | What it does | Inputs | Outputs (defaults) |
|---|---|---|---|
| `analyze_tf_kin_counts.py` | Counts phosphosites (β values) per TF and per kinase, and TFs/kinases per target gene, from the TFOpt and KinOpt result workbooks. | `--tfopt-xlsx` (default `data/tfopt_results.xlsx`), `--kinopt-xlsx` (default `data/kinopt_results.xlsx`) | `--out-dir` (default `results_scripts/`): `tf_beta_psite_counts.csv`, `kin_beta_psite_counts.csv`, `per_gene_num_tfs_num_kinases.csv` |
| `curve_similarity.py` | Computes the discrete Fréchet distance, per row, between the "Observed" and "Estimated" sheets of both workbooks (uses `common.frechet`). | `--tfopt-xlsx`, `--kinopt-xlsx` (same defaults as above) | `--out-dir` (default `results_scripts/`): `frechet_tfopt.csv`, `frechet_kinopt.csv` |
| `export_subnetworks.py` | For each node that appears in both networks, exports a k-hop subnetwork (or the whole weakly connected component with `--hops auto`) in the original `input2`/`input4` layouts. | `--input2` (kinase table), `--input4` (TF edge list), all required | `--outdir/<NODE>/<NODE>_input2.csv`, `<NODE>_input4.csv`, `<NODE>_graph.png`, `INDEX.csv`; with `--zip`, also `<outdir>.zip` |
| `find_protein_accumulators.py` | Flags proteins whose ratio of maximum predicted protein fold change to maximum predicted mRNA fold change is above `--threshold` (default 100). | `--prot`, `--rna`: networkmodel prediction CSVs (e.g. `pred_prot_picked.csv`, `pred_rna_picked.csv`), required | Prints to stdout only; writes no files |
| `mechanistic_insights.py` | Computes four descriptive readouts from a fitted networkmodel run (refractory period, kinetic lag, transcriptional saturation, feedback gain), on the run's own network (`load_run_system`). | `--output-dir` (required): a networkmodel results folder; `--cores` | `<output-dir>/Mechanistic_Discovery_Report.xlsx` |
| `temporal_sensitivity.py` | Sobol global sensitivity analysis over time (SALib) on a fitted run: c_k, and per TF its C_i, D_i, A_i, B_i and tf_scale; failed simulations are counted. | `--results-dir` (required), `--samples` (default 128), `--cores` (default 1) | `<results-dir>/global_sensitivity_analysis/gsa_<protein>.html` and `.csv` |

v0.7.0 analyses (not in the dashboard panel; see docs/Documentation/global/options_v0_7.md):

| Script | What it does | Inputs | Outputs |
|---|---|---|---|
| `experiment_design.py` | T1.6: sensitivity matrix, near-null combinations, predicted labels, designs D1–D6 | `--runs <run>...`, `--out`, `--points`, `--seed` | `<out>/experiment_design_report.md`, per run `experiment_design.json` |
| `milestone_profiles.py` | data-only profiles of every free parameter with the run's settings; labels, intervals, fit-inside verdict | `--runs`, `--out`, `--grid-size`, `--workers`, `--indices` | `<run>/profiles/`, `<out>/<run>_labels.csv`, `milestone_profiles.md` |
| `summary_table.py` | one row per run: objective, convergence, accepted starts, KKT, wall time, labels | `--runs label=folder ...`, `--out <stem>`, `--labels-dir` | `<stem>.md`, `<stem>.csv` |
| `kinopt_ensemble.py` | one networkmodel fit per accepted KinOpt start and the spread of the fitted parameters | `--conf`, `--kinopt`, `--kinopt-run-dir`, `--out`, `--tol` | `<out>/member_<id>/`, `kinopt_ensemble_*.csv`, `.md` |
| `lk1_entry_checks.py` | LK-1 entry checks: σ recovery, coverage, GP-smoothed coverage (N36), profile valley | `--out`, `--reps`, `--seed` | `<out>/lk1_entry_checks.json`, `.md` |
| `lk2_sbc.py` | LK-2 entry checks: simulation-based calibration, chain diagnostics, agreement with LK-1 profiles | `--out`, `--reps`, `--seed` | `<out>/lk2_entry_checks.json`, `.md` |
| `protwise_drive_check.py` | P10 entry check: constant vs driven protwise model on synthetic transients | `--out`, `--seed` | `<out>/` JSON and markdown |

Example:

```bash
pixi run python scripts/analysis/curve_similarity.py --out-dir results_scripts
```
