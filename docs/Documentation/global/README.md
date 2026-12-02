# Global Model Subpackage (`networkmodel`)

> **Note for contributors:** The canonical version of this documentation is `networkmodel/README.md`
> at the repository root. This docs copy (`docs/Documentation/global/README.md`) mirrors it.
> Always update the root file first, then propagate changes here.

The `networkmodel` subpackage is the computational core of the PhosKinTime framework. It simulates the dynamic coupling between rapid kinase signaling and slower gene regulatory networks (GRNs) by solving a coupled, nonlinear ODE system, and provides tooling for calibration against time-resolved phosphoproteomics, proteomics, and transcriptomics data.

Key design goals:
- High-throughput simulation through JAX numeric arrays, Diffrax integration, and sparse topologies.
- Stable, bounded regulation dynamics (saturating transcription/translation modifiers).
- Optimization-ready API (parameter packing/unpacking, single scalar JAXopt loss aggregation).
- Orphan TFs (TFs without phosphosites in the kinase network) are replaced by a proxy, one of their own targets; this is a known defect (KNOWN_ISSUES N31; see "Orphan TFs" below).

---

## Scope and Outputs

The model simulates three coupled layers per gene/protein entity:
- mRNA abundance for gene *g*: \(R_g(t)\)
- total protein abundance for gene *g*: \(P_g(t)\)
- phosphorylation-state abundances for protein *g*: \(P_{g,\cdot}(t)\) (model-dependent)

The core simulation returns time-indexed tables (typically pandas DataFrames) for:
- total protein \(P_g(t)\),
- mRNA \(R_g(t)\),
- phospho-states or phospho-observables (site-wise or state-wise, depending on topology).

---

## Notation and State Vector

We model \(G\) genes/proteins, \(K\) kinases, and (optionally) transcription factors (TFs) as a subset of proteins.

For each gene/protein \(g \in \{1,\dots,G\}\):
- \(R_g(t)\) is mRNA.
- \(P_g(t)\) is total protein.
- \(P_{g,s}(t)\) is a phosphorylation state or site-associated pool (definitions depend on the kinetic topology).

The full state vector is
$$
x(t) =
\begin{bmatrix}
R_1(t),\dots,R_G(t),\;
P_1(t),\dots,P_G(t),\;
\text{phospho states}(t)
\end{bmatrix}^\top
$$

We use:
- $u_k(t)$: observed kinase proxy input for kinase \(k\) (from MS abundance or derived activity proxy).
- $\beta_k$: learnable kinase gain scaling for kinase \(k\).
- $A$: sparse kinase-to-substrate-site adjacency (topology) from curated/constructed kinase–substrate links.
- $W$: TF-to-gene regulatory interaction matrix (GRN weights).

All equations below are written in continuous time; in practice, inputs are provided at discrete time points and integrated using a solver that respects these discrete changes (see [Implementation Notes](#implementation-notes)).

---

## Mathematical Framework

### Signaling Layer (Kinase Inputs)

Mass spectrometry typically measures abundance rather than catalytic activity. We therefore treat each kinase input as a scaled, learnable proxy:

For kinase $k$:
$$
\tilde{u}_k(t) = \beta_k \, u_k(t)
$$

For a given substrate protein $g$ and phosphorylation site (or transition) $s$, the total phosphorylation drive (“propensity”) is a sparse weighted sum over upstream kinases:
$$
\pi_{g,s}(t) = \sum_{k=1}^{K} A_{k\to(g,s)} \, \tilde{u}_k(t)
= \sum_{k=1}^{K} A_{k\to(g,s)} \, \beta_k \, u_k(t)
$$

Here $A_{k\to(g,s)}$ is typically binary (presence/absence) or may encode prior confidence/strength. In code, this is implemented as sparse lookups to avoid dense $K \times \sum_g S_g$ operations.

---

### Kinetic Topologies (Phosphorylation Dynamics)

The model supports multiple kinetic topologies to capture different biological mechanisms. Each topology specifies how phosphorylation state variables are defined and how mass flows between them.

Common parameters used across models:
- $\delta_{g,s}$: dephosphorylation (or reverse transition) rate for site/state $s$ on protein $g$.
- $\gamma_{g,s}$: degradation/turnover rate for site/state $s$ on protein $g$ (optional, when the state is explicitly tracked).

**Code symbols (KNOWN_ISSUES N8).** In the code, $\delta_{g,s}$ is `E_i`: one dephosphorylation rate per protein,
shared by all its sites (not per site). $\gamma_{g,s}$ is `Dp_i[s] + D_i` for a phosphorylated state (`D_i` = protein
degradation, applied to every state; `Dp_i[s]` = extra per-site loss of the phosphorylated form), and $\gamma_{g,0}$ is
`D_i`.
- $\rho_g$: basal protein turnover (for total protein).
- $\kappa_{g,s}$: effective forward phosphorylation rate scaling for site/state $s$ (often absorbed into $\pi_{g,s}$ depending on implementation).
For the combinatorial model the decay of state $m$ is $\gamma_{g,m} = D_i + \sum_{s \in m} \mathrm{Dp}_i[s]$: protein
turnover $D_i$ once per molecule, independent of phosphorylation, plus the loss of each phosphorylated site (N9).

**Sequential model: reaction order (KNOWN_ISSUES N20).** The sequential model phosphorylates a protein's sites one after
another in residue order (sites sorted by residue number). This order is a modelling assumption: it is not inferred
from the data, and data whose site occupancies are not non-increasing in that order cannot be represented exactly
(the initial conditions then use the running minimum, logged). The observable of site j is the sum of the states in
which site j is phosphorylated (states j..n-1).


The propensities $\pi_{g,s}(t)$ drive forward fluxes; dephosphorylation provides reverse fluxes.

#### A. Distributive / Independent (Model 0)

Assumption: sites behave independently; each site draws from a shared unphosphorylated pool $P_{g,0}(t)$ and produces a mono-phosphorylated pool $P_{g,s}(t)$.

State variables per protein $g$:
- $P_{g,0}(t)$: unphosphorylated pool.
- $P_{g,s}(t)$ for $s=1,\dots,S_g$: mono-phosphorylated pools per site.

Fluxes:
$$
F^{\text{phos}}_{g,s}(t) = \pi_{g,s}(t)\, P_{g,0}(t)
\quad,\quad
F^{\text{deph}}_{g,s}(t) = \delta_{g,s}\, P_{g,s}(t)
$$

ODEs:
$$
\frac{dP_{g,0}}{dt} =
\underbrace{\sum_{s=1}^{S_g} \delta_{g,s} P_{g,s}}_{\text{return from dephos}} -
\underbrace{\sum_{s=1}^{S_g} \pi_{g,s}(t) P_{g,0}}_{\text{forward phos}} -
\gamma_{g,0} P_{g,0}
$$

$$
\frac{dP_{g,s}}{dt} =
\pi_{g,s}(t) P_{g,0} - \delta_{g,s} P_{g,s}  - \gamma_{g,s} P_{g,s}
\quad,\quad s=1,\dots,S_g
$$

Observation mapping (common choice):
- site signal for $(g,s)$ is proportional to $P_{g,s}(t)$ (optionally normalized to $t=0$) in post-processing).

---

#### B. Sequential (Model 1)

Assumption: phosphorylation occurs in a strict order:
$$
P_{g,0} \rightarrow P_{g,1} \rightarrow \cdots \rightarrow P_{g,S_g}
$$
where $P_{g,i}$ denotes the state with exactly the first $i$ sites phosphorylated (or the $i$-th sequential stage).

Define transition propensities $\pi_{g,i}(t)$ for step $i: P_{g,i-1}\to P_{g,i}$.

Forward and reverse fluxes:
$$
F^{+}_{g,i}(t) = \pi_{g,i}(t)\, P_{g,i-1}(t)
\quad,\quad
F^{-}_{g,i}(t) = \delta_{g,i}\, P_{g,i}(t)
$$

ODEs:
$$
\frac{dP_{g,0}}{dt} =
\delta_{g,1} P_{g,1} - \pi_{g,1}(t) P_{g,0} - \gamma_{g,0} P_{g,0}
$$

For intermediate states $i=1,\dots,S_g-1$:
$$
\frac{dP_{g,i}}{dt} = \pi_{g,i}(t) P_{g,i-1} + \delta_{g,i+1} P_{g,i+1} - \delta_{g,i} P_{g,i} - \pi_{g,i+1}(t) P_{g,i} - \gamma_{g,i} P_{g,i}
$$

For the terminal state $i=S_g$:
$$
\frac{dP_{g,S_g}}{dt} =
\pi_{g,S_g}(t) P_{g,S_g-1} -
\delta_{g,S_g} P_{g,S_g} -
\gamma_{g,S_g} P_{g,S_g}
$$

---

#### C. Combinatorial / Hypercube (Model 2)

Assumption: all combinations of site phosphorylation are explicitly tracked, enabling synergistic/conditional effects. For $S_g$ sites, there are $2^{S_g}$ states.

Let $m \in \{0,1\}^{S_g}$ be a bitmask encoding a state (1 indicates phosphorylated). Denote the abundance of state $(m\) as \(P_{g,m}(t)$$.

For each site \(s\), define the neighboring states:
- \(m\) with bit \(s=0\) transitions to \(m^{(s,+)}\) where bit \(s\) is flipped to 1.
- \(m\) with bit \(s=1\) transitions back to \(m^{(s,-)}\) where bit \(s\) is flipped to 0.

A generic mass-action flux for a site flip:

$$
F^{(s,+)}_{g,m}(t) = \pi_{g,s}(t)\, P_{g,m}(t) \quad \text{if } m_s=0
$$ 

$$
F^{(s,-)}_{g,m}(t) = \delta_{g,s}\, P_{g,m}(t) \quad \text{if } m_s=1
$$

The ODE for each state \(m\) sums incoming and outgoing fluxes across all sites:

$$
\frac{dP_{g,m}}{dt} =
\sum_{s: m_s=1} \pi_{g,s}(t)\, P_{g,m^{(s,-)}} +
\sum_{s: m_s=0} \delta_{g,s}\, P_{g,m^{(s,+)}} -
\sum_{s: m_s=0} \pi_{g,s}(t)\, P_{g,m} -
\sum_{s: m_s=1} \delta_{g,s}\, P_{g,m} -
\gamma_{g,m}\, P_{g,m}
$$

Observation mapping can be site-wise:
$$
\text{site signal }(g,s) \propto \sum_{m: m_s=1} P_{g,m}(t)
$$

This topology is the most expressive but also the most expensive (\(O(2^{S_g})\) state scaling); it is only practical for small \(S_g\).

---

#### D. Saturating / Michaelis–Menten (Model 4)

Assumption: phosphorylation is enzyme-saturated at high substrate concentration, preventing “runaway” kinetics.

Let \(S(t)\) denote the relevant substrate pool for a given site/transition (often a state abundance such as \(P_{g,0}\) or \(P_{g,i}\)). The saturated forward flux for site \(s\) is:
$$
F^{\text{MM}}_{g,s}(t) =
V^{\max}_{g,s}(t)\, \frac{S(t)}{K_{M} + S(t)}
$$

We parameterize the effective maximum velocity as proportional to kinase drive:
$$
V^{\max}_{g,s}(t) = \pi_{g,s}(t)
$$

Using non-dimensionalized units, \(K_M\) is typically normalized to \(1.0\) unless explicitly estimated:
$$
F^{\text{MM}}_{g,s}(t) =
\pi_{g,s}(t)\, \frac{S(t)}{1 + S(t)}
$$

Example for an independent-site form (illustrative):
$$
\frac{dP_{g,s}}{dt} =
\pi_{g,s}(t)\, \frac{P_{g,0}}{1 + P_{g,0}} -
\delta_{g,s} P_{g,s} - \gamma_{g,s} P_{g,s}
$$

The saturating topology can be combined with sequential or distributive state definitions; the defining feature is the replacement of linear mass-action forward flux with the rational saturation term.

---

### Gene Expression Layer (GRN Coupling)

Protein levels feed back to gene expression via TF-mediated regulation. Let \(T\) be the set of TF indices, and let \(W \in \mathbb{R}^{G \times |T|}\) be the TF-to-gene interaction matrix, where \(W_{g,t}\) is positive for activation and negative for repression.

#### Transcriptional Regulation Input

Define the raw regulatory signal to gene \(g\):
$$
z_g(t) = \sum_{t \in T} W_{g,t}\, P_t(t)
$$

Optionally, a global scaling factor (`tf_scale`) is applied:
$$
\tilde{z}_g(t) = \alpha_{\text{tf}}\, z_g(t)
$$

#### Rational Hill / Bounded Modulation

We map the unbounded \(\tilde{z}_g(t)\) to a bounded synthesis modifier \(h_g(t)\) using a rational function for numerical stability and saturation.

First, input squashing:
$$
q_g(t) = \frac{\tilde{z}_g(t)}{1 + \left|\tilde{z}_g(t)\right|}
\quad\Rightarrow\quad
q_g(t)\in(-1,1)
$$

Then, activation vs repression mapping. A convenient rational form is:

Activation branch (\(q_g \ge 0\)):
$$
h_g(t) = 1 + \eta_g\, \frac{q_g(t)}{1 + q_g(t)}
$$

Repression branch (\(q_g < 0\)):
$$
h_g(t) = 1 - \xi_g\, \frac{-q_g(t)}{1 - q_g(t)}
$$

Here \(\eta_g \ge 0\) controls maximal fold-activation above baseline, and \(\xi_g \ge 0\) controls maximal fold-repression below baseline. This keeps \(h_g(t)\) bounded and avoids overflow for large \(|z_g|\).

#### mRNA and Protein Turnover

mRNA dynamics:
$$
\frac{dR_g}{dt} = s_g \, h_g(t) - d_g\, R_g
$$
where \(s_g\) is basal transcription and \(d_g\) is mRNA decay.

Protein dynamics (mass-action translation):
$$
\frac{dP_g}{dt} = k_g\, R_g - \rho_g\, P_g
$$
where \(k_g\) is translation rate and \(\rho_g\) is protein turnover.

For saturating translation (ribosome-limited), a bounded alternative is:
$$
\frac{dP_g}{dt} = k_g\, \frac{R_g}{1 + R_g} - \rho_g\, P_g
$$

---

## Biological Interpretations

### Orphan TFs: current behaviour (proxy) — a known defect, KNOWN_ISSUES N31

An *orphan TF* is a transcription factor in the TF network (`tf_net`) that is not a protein with phosphosites in the
kinase network (`kinase_net`). With the default policy an orphan TF has no state of its own. Before the model index
is built, the runner (`networkmodel/tf_orphans.py`) does three things:

1. It keeps the TF edges whose target is anywhere in the model or the data.
2. It replaces each orphan TF by one of its **own targets**, the "proxy". It prefers a target that is a kinase and
   otherwise takes a target protein with sites. Among several candidates it picks the largest TFOpt β(TF) +
   KinOpt β(candidate), with ties broken by name.
3. It renames the TF in every edge to the proxy. Edges whose TF is still not a protein with sites are dropped; the
   log shows only edge counts, no warning.

The TF matrix gets weight α·β per edge. α is the TFOpt edge weight. β is looked up under the proxy's name, so the
TF's own TFOpt β is never used. Duplicate edges are summed, and each target's TF input is divided by its row sum
Σ\|α·β\|. When the proxy is a kinase, its activity is c_k·K(t): its observed protein trajectory scaled by c_k.

Consequences:

- **Causality is reversed.** An orphan TF's activity is taken from a gene it regulates.
- **A loop appears that is not in the input network.** A TF that regulates a kinase turns into that kinase regulating
  its own transcription, a positive self-feedback.
- **c_k does double duty.** The proxy kinase's c_k enters transcription as well as phosphorylation.
- **TFOpt α and β have no effect** when each target ends with a single TF column. The row normalisation cancels α,
  and β is the proxy's (1.0 by default).

**Worked example, B4** (ABL2 subnetwork, `results_node_subnetworks/ABL2/`). The proteins with sites are ABL2 and
MAPK3, so all three TFs are orphans.

Before: the input TF network, with TFOpt α.

| TF | target | α |
|---|---|---|
| NKX3-1 | ABL2 | 0.7351 |
| NR1H3 | ABL2 | 0.2649 |
| TP53 | ABL2 | 3.5e-17 |
| TP53 | MAPK3 | 0.1515 |

All three TFs are proxied to ABL2. TP53's two candidates, ABL2 and MAPK3, are both kinases, and ABL2 scores higher.

After: the model's TF matrix (`network_tf_mat.csv` of the run).

| TF (proxy) | target | weight | TF input after row normalisation |
|---|---|---|---|
| ABL2 | ABL2 | 1.0 (= 0.7351 + 0.2649 + 3.5e-17) | `c_k[ABL2]·K_ABL2(t)` |
| ABL2 | MAPK3 | 0.1515 | `c_k[ABL2]·K_ABL2(t)` |

ABL2's transcription is driven by ABL2's own kinase activity, and MAPK3's by ABL2's. Every B4–B7 fit so far contains
this loop.

### `tf_orphan_policy`

`[networkmodel] tf_orphan_policy` (`--tf-orphan-policy`) selects how orphan TFs become regulators. The runner and the
profile rebuild share one implementation (`networkmodel/tf_orphans.py`).

- `"proxy"` (the default of v0.7.0): the behaviour described above, kept so earlier results can be reproduced exactly.
  **It introduces a self-feedback that is not in the network** (N31): an orphan TF is replaced by a proxy kinase of the
  network; a TF that regulates a kinase thus becomes that kinase regulating its own transcription (in the worked example,
  ABL2's transcription is driven by ABL2's own kinase activity).
- `"state"`: the orphan TF keeps its name and is its own mRNA and protein state; its activity is its simulated protein,
  fitted to its own data where there are any. **This is the correct structure**, but it is not the default because the
  protein states of orphan TFs have no data and move freely (KNOWN_ISSUES V29); they need constraints (for example a
  prior tying the TF protein to its mRNA, or a steady-state relation). Making `state` the default is the goal of
  [issue #86](https://github.com/bibymaths/phoskintime/issues/86).
- `"data_drive"`: the TF's activity is a monotone-cubic (PCHIP) drive through its own measured data, held and
  extrapolated like the kinase drive. `tf_data_drive_measurement` = `"mrna"` (default), `"protein"` or `"phospho"`
  (mean over sites) selects the data. Both are assumptions: TFOpt builds a TF's activity from its mRNA, and choosing
  one site per TF is planned for later. An orphan without that measurement falls back according to
  `data_drive_fallback`: `"state"` (default; it becomes its own state, as under `"state"`) or `"drop"` (it loses its
  edges), with a warning for each. The driven TF's data are the model's input, so they are removed from the loss and its
  own rate parameters are fixed (no circular use of the data). The time-resolved export and
  the SBML export do not support this mode yet.
- `"drop"`: orphan-TF edges are removed; their targets lose that regulation.

In the non-proxy modes β is the TF's own. Every replaced orphan and every dropped edge is a warning, and the run
records the policy, the proxies, the dropped edges and the driven TFs (`metadata.json` `regulators`). The ABL2
subnetwork inputs contain only mRNA data for its three orphan TFs.

---

## Known limitations

### KinOpt/TFOpt weights: vertex solutions silently delete edges (KNOWN_ISSUES N32)

KinOpt and TFOpt fit their edge weights under hard simplex constraints. Their solutions sit on vertices of the
simplex: a few edges take all the weight and the rest are exactly 0, or about 1e-17. When several regulators fit
about equally well, which one wins is close to arbitrary.

PhosKinTime currently uses the weights as they are:

- **Weights used.** The kinase→site weight in W is KinOpt α. The TF→target weight is TFOpt α × β, with β looked up
  under the proxy's name for orphan TFs (KNOWN_ISSUES N31).
- **Zero edges are deleted in effect, silently.** An edge with weight 0 stays in the network, in W and in the TF
  matrix, but contributes nothing, and no warning is given.
- **Missing edges get full weight.** An edge that is in the network but missing from the workbook gets weight 1.0.
- **Kinases and sites can be left with nothing.** A kinase whose edges are all about 0 gets a c_k with no data
  influence; it is fixed and labelled (KNOWN_ISSUES N24). A site whose edges are all about 0 has no kinase inflow; it
  is listed in `metadata.json` under `zero_influence.sites_without_kinase_inflow`.
- **Negative weights are not rejected.** α is read as is, and a TF weight α·β is negative wherever β < 0. Some TFOpt
  β values are negative.

Example, B4–B7 (ABL2 subnetwork):

| site | kinase | KinOpt α | other edges of the site |
|---|---|---|---|
| ABL2_S_620 | CDK1 | 2.7e-17 | CDK2 0.330, CDK5 0.670 |
| ABL2_S_936 | CDK1 | 1.0e-16 | MAPK3 0.955, MAPK8 0.045 |
| MAPK3_T_202 | MAPK3 | 0 | none in the subnetwork |

CDK1 has no effective edge, so `c_k[CDK1]` is fixed. MAPK3_T_202 has no kinase inflow at all: in the full KinOpt
result its weight lies on DAPK3 and the MAP2Ks, which are not in the subnetwork. On the TF side, TP53 → ABL2 has
α = 3.5e-17. Details and counts: KNOWN_ISSUES N32.

### Weight smoothing (`weight_smoothing_kin`, `weight_smoothing_tf`)

Two options, each between 0 and 1, default 0 (unchanged): λ_kin for the kinase→site matrix W and λ_tf for the TF matrix. Per
row (a site in W, a target gene in the TF matrix), over all edges of the row including zero-weight ones:

w′ = (1 − λ)·w + λ·(row sum / number of edges in the row)

- The row sum is preserved, so c_k, tf_scale and the bounds keep their meaning.
- In the TF matrix, smoothing applies to α × β before the row normalisation. A target whose TF weights are all zero
  gets uniform weights when λ_tf > 0 (a warning each).
- In W, a site whose weights are all zero also gets uniform weights when λ_kin > 0, with a warning (for example
  MAPK3_T_202 on the ABL2 subnetwork).
- A row with a negative weight is left unsmoothed, with a warning. Signed smoothing is planned with the likelihood
  phase (LK-1).
- When every edge of a target comes from the same model TF (as under the proxy on the ABL2 subnetwork), λ_tf changes
  nothing.
- Every run logs the number of zero-weight edges before and after, and records λ and these counts
  (`metadata.json` `regulators.weight_smoothing`).

---

## Parameter Dictionary

The exact set of parameters depends on topology and configuration. Common parameters include:

Gene expression:
- $s_g$: basal transcription rate of gene $g$.
- $d_g$: mRNA decay rate $\mathrm{time}^{-1}$.
- $k_g$: translation rate per mRNA $\mathrm{time}^{-1}$.
- $\rho_g$: protein turnover $\mathrm{time}^{-1}$.
- $\alpha_{\text{tf}}$: global TF scaling (`tf_scale`).
- $\eta_g$, $\xi_g$: activation/repression strength (bounded modifiers).

Kinase signaling:
- $\beta_k$: kinase gain (global multiplier per kinase).
- $A_{k\to(g,s)}$: kinase-to-site topology/strength (sparse, usually fixed).

Phosphorylation dynamics:
- $\delta_{g,s}$: dephosphorylation rate for site/state.
- $\gamma_{g,\cdot}$: state-specific degradation/turnover (optional; may be shared).

---

### Reported parameter values

Parameter values of the network model are reported as estimates only when profile likelihoods show that the data bound them on both sides (label "estimate (two-sided)"). Profiles are data-only: the prior is off for the reference optimum (a refit from the fitted values) and for every profile refit; the grid is log-spaced in physical units around the data-only optimum out to both bounds; only converged refits count, and a side with fewer than two of them is "not assessed"; a side is bounded when the data-only objective rises by at least χ²(1, 0.95)·f_ref/n_eff (n_eff = number of residuals). Under the default data term (a sum of modality MSEs) this threshold is approximate (KNOWN_ISSUES N6); with `observation_model = "log_fc_gaussian"` (v0.7.0, the −log likelihood of ln fold changes with per-modality σ) it is the exact likelihood-ratio threshold χ²(1, 0.95)/2 nats, and `profile_method = "continuation"` adds warm starts and an envelope check to the profile refits (KNOWN_ISSUES N30; see the v0.7.0 options page). Usable profile refits are converged (KKT ≤ 1e-6) or near-converged (≤ 1e-5, the objective noise level); labels resting on near-converged points end in "(approximate: near-converged)". The data-only reference is the best usable refit from the fitted values and the best kept multistart solutions. parameter_status.csv also gives value_fit (the fitted value), value_data_only (the data-only optimum), the profile interval (profile_lower, profile_upper: where the data-only objective crosses the threshold; a flat side extends to its bound) and fit_inside_interval. fit_inside_interval is decided exactly, without the profiles: it is true for every free parameter when the data-only objective at the fit is within the threshold of the data-only reference (data(θ̂_fit) − f_ref ≤ threshold; a profile is a minimum over the other parameters, so each fitted value then lies inside its exact likelihood-ratio interval), and false for every free parameter otherwise; false marks the value "fitted value set by the prior", not a point estimate. Computed profile intervals can be too narrow (profile refits may miss the valley the fit found; KNOWN_ISSUES N30), so the labels are provisional. If a profile point beats the data-only reference by more than 1e-5, the reference is refitted from that point and all profiles are recomputed (at most three rounds); parameters still beaten afterwards are "not assessed (reference unstable)". Every fitted value is listed in `parameter_status.csv` (and in metadata.json `parameter_status`) with its label: "upper limit only", "lower limit only" or "not identifiable (flat)" from a profile; "not assessed" when no profile was run; "below / above resolvable rate" when it sits at a bound set by the sampling design; "not identifiable: no data influence" when the network gives it no effect on the data. Values with any of these labels are model settings that reproduce the fit, not measurements. On the ABL2 subnetwork, 1 to 2 of 15 to 16 interior parameters per model are two-sided estimates (KNOWN_ISSUES N27 in the repository).

## Module Architecture

The package is structured to separate data management, topology construction, physics kernels, numerical integration, and optimization.

| Module | Description |
| --- | --- |
| `network.py` | Topology engine. Defines the `Index` class mapping biological entities to state-vector indices and builds sparse interaction structures. Its own orphan-TF proxy code never runs; the live proxy step is in the runner (KNOWN_ISSUES N31). |
| `models.py` | Physics kernels for distributive, sequential, combinatorial, and saturating kinetics. |
| `jax_backend.py` | Diffrax integration, JAX observables, weighted multimodal losses, and `jaxopt.ProjectedGradient` helpers. |
| `simulate.py` | Simulation orchestration. Runs the Diffrax solve and produces measured/observable outputs aligned to experimental time points. |
| `optproblem.py` | Scalar JAXopt objective wrapper. `GlobalODEScalarObjective` handles mode-aware loss aggregation and bounded optimization; `GlobalODE_MOO` rejects unsupported multi-objective usage. |
| `inference.py` | Optional multistart, profile-likelihood, and NumPyro posterior routines around the scalar objective. |
| `steadystate.py` | Initialization routines. Computes \(x_0\) by algebraic equilibrium or by mapping measured data at \(t=0\). |
| `sensitivity.py` | Analysis. Global sensitivity (e.g., Morris method) to quantify influential parameters (kinase gains, regulation strengths, etc.). |
| `config.py` | Central configuration loader for `config.toml` (paths, solver tolerances, bounds, time grids). |

---

## Configuration and Data Expectations

The typical workflow assumes:
1. `config.toml` defines dataset file paths, time point vectors per modality (protein / RNA / phospho), and solver tolerances.
2. Data loaders produce:
   - kinase proxy input table indexed by time (or aligned to nearest time buckets),
   - protein and RNA measurements for initialization and loss evaluation,
   - phospho measurements for site/state losses,
   - interaction maps (kinase–substrate and TF–target) to construct \(A\) and \(W\).

Practical requirements:
- Unique identifiers must be consistent across datasets (gene symbols / protein IDs).
- Time points should be strictly increasing; uneven spacing is supported.
- Missing values should be filtered or masked before optimization; loss functions typically include NaN guards.

---

## Implementation Notes

Numerical integration:
- Inputs \(u_k(t)\) are typically available at discrete experimental times. The current Diffrax path evaluates kinase inputs through the `KinaseInput` interpolation helper and solves with `Kvaerno4` by default.
- `DiffraxSolverConfig` exposes `Kvaerno4` and `Kvaerno5`, and absolute/relative tolerances are configured in `config.toml`.
- `ensure_jax_float64()` enforces `jax_enable_x64=True` for the numerical path.

Performance:
- The JAX backend keeps differentiable calculations in numeric arrays and avoids pandas inside the objective.
- Sparse adjacency is stored in index lists / CSR-like structures to avoid dense matrix multiplies.
- Combinatorial topology is exponential in the number of sites per protein; use only for small \(S_g\).

Stability:
- Regulation modifiers are bounded by construction; this prevents explosive transcription/translation at large regulatory inputs.
- Optional normalization (e.g., fold-change to \(t=0\)) is applied in post-processing for comparability to MS logFC conventions.

Reproducibility:
- Keep `config.toml` and interaction maps under version control.
- Persist fitted parameter sets and seeds for optimization runs; log solver tolerances and objective weights.
## Initial state (`initial_condition_policy`)

`[networkmodel] initial_condition_policy` (`--initial-condition-policy`) selects how a solve starts:

- `"data"` (default): the state built from the data (`use_initial_condition_from_data`): mRNA at its first observed
  value, protein and phosphosites from the t = 0 data. It does not depend on the parameters and is generally not a
  rest point of the model.
- `"steady_state_all"`: pre-equilibration. Every state starts at the steady state of the current parameters under the
  pre-stimulus kinase drive (its first knot, held): f(t₀, y*, θ) = 0, solved by Newton's method from the data-built
  state, with gradients by the implicit function theorem. A rest point is accepted only if max |f| ≤
  `steady_state_tol` (default 1e-8), no state is below −`steady_state_tol` and all eigenvalues of ∂f/∂y have negative
  real part; otherwise the evaluation is non-finite. The measured t = 0 values then become model predictions. A site
  without kinase inflow rests at 0, so its predicted fold change stays 1. The run records the policy, the rest point
  (`initial_conditions_steady_state.csv`) and |f| at both states (`metadata.json` `pre_equilibration`); rebuilds use
  the run's own policy.

## Observable scaling (`observable_scaling`)

`[networkmodel] observable_scaling` (`--observable-scaling`) selects how a model observable h(t) (total protein, mRNA,
phosphosite occupancy) is compared with a data series y:

- `"fold_change"` (default): prediction h(t) / h(base), base t = 0 (protein, phosphosite) or the first mRNA time.
- `"analytic_scale"`: prediction s·h(t) with s = Σ w y h / Σ w h², the exact minimiser of the series' weighted squared
  residual, recomputed in closed form at every evaluation (hierarchical optimisation, Loos et al. 2018).
- `"analytic_scale_offset"`: prediction s·h(t) + b with s = cov_w(h, y) / var_w(h) and b = ȳ − s·h̄.

s and b are not fitted parameters and have no prior. Scales are bounded below by s_min = 1e-6, and offsets are signed.
The residual is convex in s once b is profiled out, so the bounded solution is s = max(s_free, s_min) with
b = ȳ − s·h̄. A series at s_min is predicted by its offset alone; such series are logged as warnings and recorded
(`observable_scales.csv`, `metadata.json` `observable_scaling`: `n_scale_at_lower_bound`, `series_at_lower_bound`).
A degenerate series (h ≡ 0, or constant h with an offset) gets s = s_min, which leaves its prediction unchanged. The data are still scaled by `scaling_method`, which also sets the kinase drive and some
bounds. The number of effective observations used for profile thresholds is not changed by the offsets. Rebuilds use
the run's own setting; the stand-alone analysis scripts predict fold changes only.

## Priors file (objective prior)

The fit's prior term is declared in a priors file, `[networkmodel] prior_file` in `config.toml` (or `--prior-file`;
relative paths are resolved against the config file's folder). The objective adds the prior only through
`networkmodel.priors.Prior`; model and objective code hold no centres or widths.

- **`priors_lognormal.toml` (default since Phase MX, PRIOR-B).** Rates and scales: ln θ ~ N(ln c, s²) with c the
  geometric middle of the parameter's design box and s = (ln max − ln min)/4 (the design bounds at ±2 sd). c_k:
  centred on the KinOpt β when β > 0; when β ≤ 0 or missing, on the design middle (recorded with the source
  "KinOpt β ≤ 0: not usable as centre"; the kinases are listed in `metadata.json` `priors.fallback_centres`).
  tf_scale: flat. Strength: one pseudo-observation per parameter, summed: κ₁ = mean over modalities with
  N_m > 0 and λ_m > 0 of λ_m · noise_var_m / N_m, with N_m the run's number of observations per modality, λ_m the
  modality weight and noise_var_m the per-modality residual-variance scale. `noise_var` in the file selects it:
  `"design_delta"` (default) δ² with δ = 0.1, the design-bound relative noise, for every modality; `"pilot"`
  σ̂²_m = RSS_m / n_eff,m of one prior-off fit run before the multistart (warm-started from the first start); or a
  table `{protein = …, mrna = …, phospho = …}`. The rule, the values and κ₁ are recorded in `metadata.json`
  (`priors.calibration`, `priors.pseudo_observation_weight`) and in `priors_resolved.csv`.
- **Optimizer coordinate** (`[networkmodel] parameterisation`, `--parameterisation`): `"softplus"` (default,
  θ = softplus⁻¹(k), as in v0.6.0) or `"log"` (θ = ln k). Bounds, starts and priors map to the chosen coordinate;
  the value is recorded in `metadata.json` `effective_settings`, and rebuilds of a finished run use the run's
  own coordinate.
- Pooling is meant for **large networks**, where a group has many members. In a pool of two or three members τ is
  not informed by the data and means little (observed on the ABL2 subnetwork, two-member D_i and B_i pools). Keep the
  default `"none"` on such networks.
- **Pooling** (`[group.<name>] pooling`, any group except `tf_scale`, which is a single parameter; family
  `lognormal`): three modes. With `group_by = "<file.csv>"` (columns `entity`, `subgroup`, relative to the priors
  file) each subgroup is pooled on its own; entities not listed form the subgroup `default`. Fixed parameters (no data
  influence) are never pooled. The default is `"none"`.
    - `"none"`: independent log-normal priors.
    - `"fixed_tau"`: ln θ ~ N(μ, τ²) with exp(μ) fitted as one hyperparameter on the tail of θ (hyperprior
      N(mean ln design middle, `mu_width`², default the members' mean sd_log)) and τ fixed by the file (`tau`,
      default 1.0 on the ln scale). It appears as `c_k_hyper[mu]` (`<group>_hyper[<subgroup>][mu]`).
    - `"empirical_bayes"`: μ and τ from a Laplace-approximate marginal likelihood, in an outer loop of at most 20
      iterations around the usual fit. Run 0 fits with the independent prior (`"none"`); each iteration then fits with
      (μ, τ) fixed, warm-started from the previous optimum, computes the posterior variances V_k of ln θ from the
      exact Hessian of the penalised objective at the optimum (Hessian-vector products and conjugate gradients above
      500 free parameters), and updates μ = mean(ln θ̂_k) and τ by a MAP step in ln τ on
      S = Σ((ln θ̂_k − μ)² + V_k) with ln τ ~ N(0, 1). Members at a bound, or in a direction where the Hessian is not
      positive definite, are left out of the τ update and flagged. It stops when μ and τ change by less than 1e-3
      (relative; μ absolute while |μ| < 1) in two consecutive iterations; the objective change is recorded, not used.
      τ at the floor 0.05 is an error, not a result; no convergence in 50 iterations is recorded as
      `empirical_bayes_not_converged` with the last iterate and flagged in the log, `metadata.json` (`flags`,
      `converged`) and `priors_resolved.csv`. Needs strength
      `"pseudo_observation"`. Recorded in `metadata.json` `pooling` (per iteration: μ, τ, objective terms, V_k
      summary; final μ, τ and each member's shift in ln θ against `"none"`) and as `<group>_pool[...]` rows in
      `priors_resolved.csv`. The variances assume one residual scale for all modalities, so they are approximate when
      λ_m · noise_var_m / N_m differs between modalities.
- Why τ is not simply fitted: estimating τ jointly with the group members under point estimation (MAP) was removed.
  The objective then drives τ to its lower bound and pools every member to one value (observed on B5; KNOWN_ISSUES
  N27/N29). Empirical Bayes is the point-estimate approximation of the hierarchical model; full posterior sampling of
  that model belongs to the NUTS phase.
- **`priors_legacy.toml`** reproduces the v0.6.0 prior exactly: `lambda_prior · mean over all parameters of
  (θ − default)²` on the linear scale.

Three roles are kept apart: the objective prior (this file), the initialisation (log-uniform multistart starts inside
the bounds, recorded in the file's `[initialization]` section) and the bounds (unchanged; the prior is validated
against them).

```toml
[global]
mode = "penalty"            # "penalty" | "likelihood" | "none" (none = the data-only objective)
strength = "regularization_lambda"   # a number, or the config's lambda_prior
aggregation = "mean"        # penalty mode: "mean" or "sum" over the fitted parameters
source = "..."              # required

[group.B_i]                 # groups: c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale
family = "lognormal"        # normal | lognormal | halfnormal | flat | hierarchical_lognormal
center = "design_geomean"   # a number | design_geomean | kinopt_beta (c_k; center_floor, center_fallback)
width = "design_range/4"    # sd on the family's scale (sd_log for lognormal)
source = "..."              # required: where the value comes from

[entity."B_i:ABL2"]         # optional override for one parameter
```

Validation at load: every fitted parameter covered, unknown keys refused, centre inside the bounds, at least 95 % of
the prior mass inside the bounds (or `waiver = "<reason>"`), widths > 0. Parameters fixed for lack of data influence
are kept in the term but not validated. Penalty mode: `strength · Σ r²` (or the mean), r the standardized residual
(`(ln θ − ln c)/w` for lognormal). Likelihood mode: the families' normalized negative log densities with widths
`w/√strength` (strength = pseudo-observations).

Provenance: every run writes `priors_resolved.csv` (one row per parameter: family, centre, width, scale, source,
bounds, mass inside the bounds) and its sha256 to `metadata.json` (`priors`). Rebuilds with the prior read the run's
own `priors_resolved.csv`, never the current files; data-only profiles use no prior. `Prior.to_petab()` and
`Prior.to_numpyro()` translate a resolved prior to PEtab parameter-table prior columns and NumPyro distributions.

## Time-resolved export

`time_resolved/` holds every model quantity of a finished run over time, at the knot times and on a continuous
grid. It is off by default: pass `--export-time-resolved` (optionally `--export-fluxes`) to the networkmodel
runner, or rebuild it later from a finished run folder without refitting:

```bash
pixi run time-resolved --run-dir <run folder> [--t-end 1440] [--export-fluxes]
# = python -m networkmodel.time_resolved --run-dir <run folder> ...
```

**Principle.** Every exported quantity is computed by the same functions the right-hand side evaluates, at the
requested times. Nothing is re-interpolated:

- constants: their fitted value (broadcast to every time point for convenience);
- `K_raw`, `Kt = c_k·K_raw` and `S = W·Kt`: from the kinase-drive evaluation (PCHIP + `drive_extrapolation`),
  exact at any time;
- state-dependent quantities (driver activity, TF input, effective synthesis, all states, dy/dt, fluxes): from
  one ODE solve at those times with the run's own solver configuration, then the right-hand side's formulas
  (`networkmodel.backend` `rhs_aux` and `rhs`).

S or any state-dependent quantity is never PCHIP- or linearly interpolated from values at the knots or the
observation times: PCHIP is nonlinear, so PCHIP(Σ W·c_k·K) ≠ Σ W·c_k·PCHIP(K).

**Two time sets, one evaluation.** `knots/` holds the kinase knot times plus every modality's observation times
(column `time_label`: `knot`, `obs_protein`, `obs_phospho`, `obs_rna`, joined with `;`). `continuous/` holds 600
linear and 400 log-spaced points (from the first positive knot) plus all knot-set times, from t0 to `--t-end`
(default: the last knot). Both are slices of a single solve over their union, so values at shared times are
identical. The states agree with the fit's own solve to solver accuracy (within 2e-7 absolute at the observation
times; one combined solve, so not bit for bit). Times after the last knot are marked `extrapolated = True`; the policy is recorded in
`time_resolved/metadata.json`.

**Rebuild check.** The model is rebuilt from the run's own files (network exports, `fitted_params_picked.json`,
`metadata.json` effective settings, `diagnostics/dense_trajectories.csv`). The export refuses to run unless the
rebuilt model reproduces the run's saved dense trajectories (`rebuild_check` in `time_resolved/metadata.json`).

| File | Content |
|---|---|
| `constants.csv` | parameter, group, entity, value, raw value (softplus⁻¹), bounds, status labels |
| `{knots,continuous}/kinase_drive.csv` | `K_raw:<kinase>`, `Kt:<kinase>` |
| `{knots,continuous}/S_sites.csv` | S per site (`<protein>_<site>`) |
| `{knots,continuous}/driver_activity.csv` | P per protein (the kinase drive for kinase proteins, else the total phosphorylatable protein) |
| `{knots,continuous}/tf_input.csv` | TF input per protein |
| `{knots,continuous}/effective_synthesis.csv` | effective mRNA synthesis A_eff,i(t) |
| `{knots,continuous}/states.csv`, `dydt.csv` | all states (named as in `diagnostics/dense_trajectories.csv`) and dy/dt |
| `{knots,continuous}/fluxes.csv` | with `--export-fluxes`: every transition (time, flux, protein, site, from_state, to_state, value); combinatorial model only for proteins with ≤ 64 states |
| `long.parquet` (or `long.csv`) | time, time_set, quantity, entity, value, extrapolated |
| `time_resolved.npz` | the arrays and entity name lists |
| `metadata.json` | both grids, solver tolerances, drive extrapolation and τ, model, commits, input hashes, parameter source, rebuild check |

`S_rates_picked.csv` and `diagnostics/dense_*.csv` are unchanged. `S_rates_picked.csv` holds the knot times
only; use `time_resolved/` for S at other times.

## Scalar Inference Extensions

After deterministic fitting, the PhosKinTime global workflow can run optional scalar-objective inference utilities from `networkmodel.inference` without changing the public config schema:

- **Multistart local inference** runs repeated `jaxopt.ProjectedGradient` solves from deterministic bounded starts. Each worker receives its own copied residual/loss metadata, including observed arrays, active layer terms, bounds, fixed-parameter metadata, solver settings, regularization values, and mode metadata. Failed starts are recorded in `optimization/multistart_summary.csv`; the run raises only when every start fails.
- **Profile likelihood** (data-only) first refits the data-only objective (prior off) from the fitted values (`profiles/profile_reference.json`: f_ref, threshold, n_eff), then fixes one parameter at a time on a log-spaced physical grid centred on that reference and re-optimizes the remaining parameters with the data-only objective, walking outward from the reference on each side. The implementation saves per-parameter profiles and a combined summary in `profiles/`; deltas are relative to f_ref. Approximate under the default data term (N6); exact likelihood-ratio threshold under `observation_model = "log_fc_gaussian"` (v0.7.0).
- **Bayesian posterior analysis** uses NumPyro when installed. The posterior model remains JAX-compatible, uses the deterministic scalar objective as the likelihood contribution, includes only active data-layer terms through the objective, and writes samples, summaries, diagnostics, and posterior predictive scalar diagnostics to `posterior/`.

Outputs are organized as:

```text
results/
  optimization/best_fit.csv
  optimization/multistart_summary.csv
  optimization/multistart_parameters.csv
  profiles/profile_likelihood_summary.csv
  profiles/profile_likelihood_<parameter>.csv
  posterior/posterior_samples.csv
  posterior/posterior_summary.csv
  posterior/posterior_predictive.csv
  plots/multistart/
  plots/profile_likelihood/
  plots/posterior/
```

Parallel multistart execution uses conservative JAX/XLA settings by default (`OMP_NUM_THREADS=1` and `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1` unless already set) to avoid oversubscription. The selected strategy is logged before starts are launched.
