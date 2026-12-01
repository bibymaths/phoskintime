# Run folder layout

A network-model run (`phoskintime run`, `networkmodel.api.run`, the app) writes one folder (`[networkmodel] output_dir`
or `--output-dir`). Use a new folder for every run. The main files:

| Path | Contents |
|---|---|
| `metadata.json` | Provenance: the code (git commit, dirty flag, code fingerprint), package version, environment, every input with its sha256, the effective settings and options, the KinOpt/TFOpt workbooks' provenance, input counts (`inputs_report`), multistart acceptance, parameter status. |
| `config_resolved.yaml`, `command.txt`, `console.log`, `logs/` | The configuration the run used, how it was started, its console output and module logs. |
| `parameter_status.csv` | Every fitted parameter with its value, bounds, identifiability label, data-only value and profile interval (see the README's Known limitations). |
| `model_parameters_*.csv` | Fitted parameters per gene, per site and per kinase. |
| `model_trajectories.csv`, `pred_*_picked.csv`, `residuals_table.csv` | Observed and predicted fold changes, predictions per layer, residuals. |
| `observations_scaled/` | The scaled observations the fit used (the raw inputs are not changed). |
| `optimization/` | `multistart_summary.csv` (every start: objective, convergence, KKT, acceptance), `multistart_parameters.csv`, `best_fit.csv`, `frechet_selection.csv` (Fréchet distance of every candidate and the selected one). |
| `profiles/` | Profile likelihoods (when `profile_likelihood = true`): `profile_reference.json` (data-only optimum, threshold, rule), `profile_likelihood_*.csv`. |
| `posterior/` | Posterior samples, summary and diagnostics (when `posterior_sampling = true`). |
| `diagnostics/` | Dense trajectories and the dense kinase drive. |
| `network_W_global.csv`, `network_tf_mat.csv` | The kinase–site and TF–target weights the model used. |
| `priors_resolved.csv` | The prior of every parameter as resolved for this run. |
| `posterior_payload/` | What a rebuild of the run needs (profiles, posterior, analyses and exports rebuild the run from it). |
| `plots/`, `tables/` | Figures, and copies of the main tables. |
| `<run name>.pkt.zip` | The [run bundle](Documentation/bundle.md): the run's tables, provenance and checksums in the published format that [PhosKinTime-Vis](https://github.com/bibymaths/phoskintime-vis) reads (`--no-bundle` skips it). |
| `analysis/<name>/` | Outputs of analyses started from the app. |

`common/results.py` writes `metadata.json`, `command.txt` and `console.log` and creates the standard folders
(`tables/`, `plots/`, `logs/`, `reports/`, `artifacts/`).
