# Network model options added in v0.7.0

Every option below is declared once in `networkmodel/options.py` (config key in `[networkmodel]`, command-line flag
`--<key-with-dashes>`, recorded in `metadata.json` `effective_settings.options`, read back by every rebuild of a run).
**Every default is the behaviour before v0.7.0**; which defaults change is decided in the v0.7.0 contract freeze.

## Inputs (`networkmodel/io.py`)

One loader per input: kinase network (input2), TF network (input4), MS (input1: protein rows have an empty Psite,
phosphosite rows a site), RNA (input3, optional), the KinOpt and TFOpt workbooks, and CollecTRI (only for
`tf_sign_source = "network"`). The fit, every rebuild (profiles, posterior, multistart workers) and the analysis and
export scripts build the network through one function, `networkmodel.PosteriorObjective.build_run_system`. Counts of
what was read, dropped or defaulted are in `metadata.json` `inputs_report`; a wide file with more time columns than its
time grid stops the run. The former `phospho` input key was never read and is ignored with a warning.

| key | values | meaning |
|---|---|---|
| `missing_alpha_policy` | `one` (default) \| `row_mean` \| `drop` | an edge the KinOpt/TFOpt "Alpha Values" sheet does not list gets α = 1.0, the mean α of its row's covered edges, or is removed (KNOWN_ISSUES N35) |
| `tf_sign_source` | `beta` (default) \| `network` \| `none` | sign of a TF edge: the sign of TFOpt's TF-level β (weight α·β), CollecTRI's mode of regulation (weight sign·α·\|β\|), or every edge activating (α·\|β\|) |
| `tf_sign_policy_missing` | `activating` (default) \| `drop` \| `error` | `network`: an edge CollecTRI gives no sign |
| `collectri` | path | CollecTRI file (`source_genesymbol`, `target_genesymbol`, `is_stimulation`, `is_inhibition`); its sha256 is recorded |
| `ck_prior_centre` | `kinopt_beta` (default) \| `design` | centre of the c_k prior and c_k's start: KinOpt's kinase-level β, or the geometric middle of the c_k design box (KinOpt's β is a share inside its activity mixture, not a scale; N38) |
| `kinopt_alpha_source` | `workbook` (default) \| `ensemble_mean` \| `ensemble_member` | KinOpt α/β from the workbook (the selected start), the mean over the accepted starts within `kinopt_ensemble_tol` of the best, or one start (`kinopt_ensemble_member`); per-start results from `kinopt_run_dir` (`General/multistart_params.npz`), checked against the workbook |

## Regulators and weights (`networkmodel/tf_orphans.py`)

`tf_orphan_policy`, `tf_data_drive_measurement`, `data_drive_fallback`, `weight_smoothing_kin`, `weight_smoothing_tf`
are unchanged (see the External tools page). New:

| key | values | meaning |
|---|---|---|
| `weight_smoothing_signed` | `exclude` (default) \| `magnitude` | a row with a negative weight is left unsmoothed, or smoothed on \|w\| with each edge keeping its sign (target sign·Σ\|w\|/n) |
| `weight_smoothing_estimate` | `false` (default) \| `true` | λ_kin and λ_tf become two fitted parameters (`lambda_kin`, `lambda_tf`; box `[1e-6, 1]`, flat prior); the model uses W(λ) = (1 − λ)·W + λ·W₁ at every evaluation; they can be profiled |

## Optimizer (`networkmodel/optimizers.py`)

| key | values | meaning |
|---|---|---|
| `optimizer` | `lbfgsb` (default) \| `projected_gradient` \| `scipy-slsqp` | `scipy-slsqp`: SciPy SLSQP with the exact JAX gradient (no finite differences), the raw box as hard bounds, as KinOpt 0.11.0 / TFOpt 0.2.0 |
| `slsqp_ftol`, `slsqp_maxiter` | 1e-12, 20000 | SLSQP stopping criteria (KinOpt's values) |
| `kkt_stationarity_tol` | 1e-5 | KKT verdict: max\|g − μ_l + μ_u\| / max(1, ‖g‖∞) |
| `multistart_parallel` | `threads` (default) \| `processes` \| `sequential` | with cores > 1: one process with threads, spawned worker processes (XLA/OpenMP/BLAS limited to one thread each; each rebuilds the problem from the run's `model_spec/` and checks the objective at θ_start; results identical to sequential), or one start after another |

Every start of every optimizer records the KinOpt/TFOpt acceptance (`optimization/multistart_summary.csv`,
`metadata.json` `multistart`): `optimizer_success`, `max_residual` (bound violation, accepted ≤ 1e-10), the KKT verdict
(`kkt_stationarity`, `kkt_passed`: primal ≤ 1e-10, dual ≤ 1e-10, complementarity ≤ 1e-8) and `accepted`. With
`scipy-slsqp` the kept start is the accepted start with the lowest objective; the other optimizers keep the lowest
objective.

## Likelihood (LK-1)

| key | values | meaning |
|---|---|---|
| `observation_model` | `linear_fc_mse` (default) \| `log_fc_gaussian` | data term: Σ_m λ_m·MSE_m of the fold changes, or the −log likelihood of ln fold changes |
| `noise_sigma` | `estimated` (default) \| `fixed` | `log_fc_gaussian`: σ_m is a parameter of the problem with the prior ln σ_m ~ N(ln δ_m, `bayes_sigma_prior_sd`), or σ_m = `noise_delta_<m>` (replaces the former `profiled`) |
| `noise_delta_protein`, `noise_delta_mrna`, `noise_delta_phospho` | 0.1 | per-modality δ (sd of ln FC): the fixed σ and the centre of the σ prior |
| `observable_reference` | `baseline_time` (default) \| `control` | data scaled to their first time and the model divided by its value there, or data as fold changes against the control as given (`scaling_method = "none"`) and the model divided by its pre-stimulus steady state (`initial_condition_policy = "steady_state_all"`) |
| `n_eff_rule` | `rows` (default) \| `autocorrelation` | effective sample size behind the profile threshold; `autocorrelation`: n·(1 − ρ)/(1 + ρ) per modality from the lag-1 autocorrelation of the residuals (GP-smoothed MS means, N36) |
| `profile_method` | `legacy` (default) \| `continuation` | `continuation`: warm starts from θ̂_fit and the data-only reference, an envelope check, early stop per side after `profile_stop_after` points above the threshold (N30) |

With `log_fc_gaussian` the observations are z_r = ln obs_r ~ N(ln pred_r, σ_m² / w_r) per modality m (protein, mRNA,
phospho), over the rows with weight > 0 except baseline rows whose observed fold change is exactly 1:
NLL = Σ_m [n_m ln σ_m + RSS_m/(2σ_m²) + (n_m/2) ln 2π − ½ Σ ln w_r]. The λ_m only select modalities (0 = left out). The
priors file must be in mode `likelihood` (`priors_likelihood.toml`: the PRIOR-B centres and widths as log-normal
densities) or `none`; a penalty-mode file is refused (units). Profile thresholds: the exact likelihood-ratio value
χ²(1, 0.95)/2 = 1.92 nats (× n/n_eff under `autocorrelation`).

**Noise, one treatment per observation model** (`networkmodel/noise.py`; owner decision 2026-12-02). `linear_fc_mse`
has no noise parameter (fixed weights λ_m; PEtab states it as the fixed σ_m = sqrt(N_m / (2 λ_m))). `log_fc_gaussian`
with `noise_sigma = "estimated"`: σ_m (one per modality with likelihood rows) is a parameter of the problem, appended to
θ after the model parameters (and any prior hyperparameters) as `sigma[<modality>]`, in the same raw coordinate as the
other positive parameters (softplus, or ln under `parameterisation = "log"`), start δ_m (multistart start 0; the
other starts draw σ_m log-uniformly in its bounds), bounds δ_m·e^(∓5·sd). Its
prior is LK-2's ln σ_m ~ N(ln δ_m, sd) (sd = `bayes_sigma_prior_sd`; the normal density on ln σ_m) and is part of the
prior term. The fit and the profiles optimise σ_m jointly with θ; PEtab estimates σ_m with that prior; LK-2 samples
it. The profiles use the data-only objective (no prior term, so no σ prior): at each profile point σ_m are nuisance
parameters optimised with the other parameters, and their minimum is the closed-form profiled likelihood
(σ̂_m² = RSS_m/n_m, the former `profiled` value), so the exact χ² threshold above is unchanged.

## Bayesian posterior (LK-2, `networkmodel/bayes.py`)

`posterior_sampling = true` is allowed only with `observation_model = "log_fc_gaussian"`. NUTS (NumPyro, dense mass,
target acceptance `bayes_target_accept`, `bayes_chains` chains in worker processes, initialised at the fit),
`posterior_num_warmup` / `posterior_num_samples` per chain. The model: ln θ_j = ln c_j + w_j·z_j (non-centred) for the
log-normal prior rows, log-uniform in the box for flat rows, ln σ_m ~ N(ln δ_m, `bayes_sigma_prior_sd`), and the LK-1
likelihood. `bayes_pooling = c_k | all`: full hierarchical pooling, μ_g ~ N(mean ln c, mean w), τ_g ~
HalfNormal(`bayes_tau_scale`), ln θ_j = μ_g + τ_g·z_j. Outputs in `posterior/`: samples, a summary with split R-hat,
bulk ESS, the contraction of ln θ_j (1 − Var_post/Var_prior) and its band (> 0.9 data-determined, 0.5–0.9 partly,
0.2–0.5 weakly, < 0.2 prior-dominated), and diagnostics ("clean": R-hat < 1.01, ESS > 400, no divergence).

## Analyses and validation

- **Experiment design (T1.6):** `phoskintime analyze design --runs <run> --out <dir>`: the
  sensitivity matrix of the standardised observables (∂/∂ln θ through the ODE solve), its near-null combinations,
  predicted labels, and designs D1–D6 scored by rank, Δ log det F and the smallest eigenvalue on the flat subspace.
- **Milestone profiles:** `phoskintime analyze profiles --runs <run> ... --out <dir>`: data-only profiles of
  every free parameter with the run's own profile settings; labels, intervals, fit-inside-interval verdict.
- **Summary table:** `phoskintime analyze summary --runs B4=<run> ... --out <stem>`: one row per run (objective,
  convergence, accepted starts, KKT, wall time, labels).
- **KinOpt ensemble:** `phoskintime analyze kinopt-ensemble`: one fit per accepted KinOpt start and the spread.
- **Entry checks:** `tools/lk1_entry_checks.py`, `tools/lk2_sbc.py`.
- **PEtab / AMICI (VAL):** `phoskintime export petab --run <run> --out <dir>` (every model family; the SBML is
  checked against the JAX right-hand side and every observable formula against PhosKinTime's own prediction), then
  `pixi run --manifest-path validation/petab/pixi.toml compare --problem <dir>/problem.yaml` (see
  `validation/petab/README.md`).

Every run writes its model specification `model_spec/` (written once; θ̂ and `fit.json` after the fit), from which
these tools rebuild the run's problem (`networkmodel.problem.load_problem`; it checks the inputs' sha256 and that the
rebuilt objective at θ̂ equals the fit's within 1e-8 relative, else the step fails).
