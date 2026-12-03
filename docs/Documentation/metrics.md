# Metrics and Distance Measures

This page documents the metrics used in PhosKinTime to evaluate model fit quality.

---

## Fréchet Distance (`phoskintime/common/frechet/distance.py`)

### What it is

The **discrete Fréchet distance** is a measure of similarity between two ordered sequences of
points (curves). Informally, it is the minimum "leash length" required for a person walking along
one curve and a dog walking along the other — both moving forward only, never backward — to stay
connected.

For two curves $P = (p_0, p_1, \dots, p_n)$ and $Q = (q_0, q_1, \dots, q_m)$, the discrete
Fréchet distance is:

$$
d_F(P, Q) = \min_{\alpha, \beta} \max_{i} \, d(p_{\alpha(i)}, q_{\beta(i)})
$$

where $\alpha$ and $\beta$ are monotone traversals of the two curves.

### Implementation

`phoskintime/common/frechet/distance.py` provides a Numba JIT-compiled function:

```python
from phoskintime.common.frechet import frechet_distance

score = frechet_distance(true_coords, pred_coords)  # returns float
```

- Inputs: 2D arrays of shape `(T, D)` where `T` is the number of time points and `D` is the
  number of dimensions (observables per time point).
- Returns: a single `float64` scalar — the discrete Fréchet distance.
- Uses `@njit(parallel=True)` with Numba for JIT compilation and parallelized pairwise distance
  computation.

The dynamic programming recurrence:

```
cost[0, 0] = dist[0, 0]
cost[i, 0] = max(cost[i-1, 0], dist[i, 0])
cost[0, j] = max(cost[0, j-1], dist[0, j])
cost[i, j] = max(min(cost[i-1,j], cost[i,j-1], cost[i-1,j-1]), dist[i,j])
```

The final result is `cost[-1, -1]`.

### Where it is used

- **`phoskintime/networkmodel/runner.py`**: Fréchet distances between the observed and predicted time series are computed for the
  kept fit (the repeat with the lowest PhosKinTime objective; they do not select it). They are saved in
  `optimization/frechet_selection.csv` (per layer and in total) and in the run bundle's `metrics` table.
- **`phoskintime analyze similarity`** (`phoskintime/networkmodel/analysis/curve_similarity.py`): computes per-row Fréchet distances
  between observed and estimated columns in `tfopt_results.xlsx` / `kinopt_results.xlsx` (result
  workbooks of the external TFOpt/KinOpt tools; see [External tools](external_tools.md)).

### Fréchet vs RMSE

| Property | RMSE | Discrete Fréchet |
|---|---|---|
| Sensitive to point-to-point order | No | Yes |
| Penalizes shape mismatch (timing shift) | Poorly | Well |
| Scale-dependent | Yes | Yes |
| Normalized | No (raw units) | No (raw units) |
| Interpretable threshold | No | No |
| Computational cost | O(T) | O(T²) |

Use Fréchet distance when **trajectory shape and timing** matter (e.g., detecting phase lags or
peak shifts). Use RMSE when you only care about average point-wise deviation.

### Normalization and Thresholds

The Fréchet distance values in PhosKinTime are **not normalized**. They are in the same units
as the input data. Use them for **ranking** fits (lower = more similar trajectory), not as
absolute quality judgments. Establish a baseline distribution (e.g., median across all proteins)
to contextualize individual scores.

### Performance

- Numba JIT compilation occurs on first call. Subsequent calls reuse the compiled binary.
- The `parallel=True` flag enables Numba's parallel loop (`prange`) for the pairwise distance
  computation.
- For large `T` (many time points), the O(T²) dynamic programming step dominates.
- Typical phosphoproteomics time series have T ≤ 15 time points, making the function fast.

---

## Loss Functions (Optimization)

The network model has one loss, the weighted mean squared error per modality (KNOWN_ISSUES N3); it is not
configurable.

The KinOpt and TFOpt loss codes (`loss_type`) belong to those separate tools and are documented
there; see [External tools](external_tools.md).

### Network model data terms (`phoskintime/networkmodel/objective_np.py`)

The objective reports one data term per modality in its breakdown (`Problem.terms(theta)["breakdown"]`, and
`picked_objectives.json` of a run):

| Term | `linear_fc_mse` | `log_fc_gaussian` |
|---|---|---|
| `protein` | weighted MSE on protein fold changes | −log likelihood of the protein ln fold changes |
| `mrna` | weighted MSE on mRNA fold changes | −log likelihood of the mRNA ln fold changes |
| `phospho` | weighted MSE on phosphosite fold changes | −log likelihood of the phosphosite ln fold changes |

Under `linear_fc_mse` the data term is Σ_m λ_m·MSE_m; under `log_fc_gaussian` it is the sum of the modality terms, and
the breakdown also gives σ_m, RSS_m and n_m per modality.

---

## Sensitivity Metrics (`phoskintime/networkmodel/sensitivity.py`)

After global optimization, trajectory-based sensitivity is computed. The sensitivity metric
aggregates the model output into a scalar before computing Morris elementary effects:

| Metric | Description |
|---|---|
| `total_signal` | Sum of all state values at all time points |
| `mean` | Mean state value across time |
| `variance` | Variance of state values across time |
| `l2_norm` | L2 norm of the trajectory vector |

Set via `sensitivity_metric` in `config.toml` under `[networkmodel]`.
