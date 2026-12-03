# N31 decision report: orphan-TF modes (provisional, N38)

> **Decision (2026-12-02, owner).** `data_drive` is the only `tf_orphan_policy`; `proxy`, `state` and `drop` were
> removed for now. Evidence (Part E, 64 starts per model, the SBML/sbmlsim engine): on B4–B7 `data_drive` lowers the
> data term against `proxy` by 6.0 / 9.5 / 7.4 / 6.5 % (almost all mRNA) and removes the self-feedback of N31. The
> data-driven TFs' own rate parameters (A–E) stay fixed and are left out of the prior term: their mRNA and protein
> states are modelled but nothing reads them and no data constrain them. Once interaction data for those TFs are fed
> into the network, they enter the model universe as modelled proteins. A TF without the chosen data still falls back
> to its own state (`data_drive_fallback = "state"`) or loses its edges (`"drop"`). The report below is the earlier,
> provisional analysis.

Final phase A2 (DECISIONS_S6 items 4–5, DECISIONS_S6B 5, DECISIONS_N38 3). From the existing chain outputs; no new fits.
Sources: the N31 chain records (20-start chain, snapshot c93bc89, stopped by the owner
2026-11-30 ~10:35) and the S5 evaluation (5 starts per run), archived with the phase records. Thresholds: N26 (objective differences
< 1e-7 relative and KKT differences < 5e-7 are not results).

## Status of the evidence

| mode | runs with 20 starts | runs with 5 starts only |
|---|---|---|
| proxy (default, the N31 defect) | B4 (blorn), B5, B6, B7 (kivdul) | — |
| state | B4 (kivdul) | B5, B6, B7 (S5) |
| data_drive (mRNA; fallback state) | — | B4–B7 (S5) |
| drop | — | B4–B7 (S5) |

**Provisional (N38).** Every comparison below uses the same W in every mode (like for like), but W comes from the
KinOpt workbook affected by K1/N38 (every KinOpt α suspect: all of B4–B7's W rows, ABL2 S_620, S_936, Y_439 and
MAPK3 T_202), and the c_k centres and starts come from KinOpt's kinase-level β (also affected; ck_prior_centre = design
is the correction, A1). The TF side used the pre-0.2.0 TFOpt workbook (T6). The ranking of the modes is therefore
provisional; it is to be confirmed on the KinOpt 0.11.0 / TFOpt 0.2.0 inputs (E3: the leading modes on B4–B7).

## Shared residual set (observations in every mode's loss: protein 28, mRNA 18, phospho 56 rows on B4–B7)

20-start chain (data terms on the shared set; full loss with the prior):

| B | mode | shared data terms | protein | mRNA | phospho | full loss | starts at best | `c_k[ABL2]` |
|---|---|---|---|---|---|---|---|---|
| B4 | proxy | 0.034393 | 0.009428 | 0.018232 | 0.006733 | 0.040919 | 20/20 | 0.1823 |
| B4 | state | 0.032997 (−4.06 %) | 0.009427 | 0.016939 | 0.006631 | 0.048021 | 18/20 | 0.1245 |
| B5 | proxy | 0.036212 | 0.010523 | 0.018731 | 0.006957 | 0.044079 | 15/20 | 0.07252 |
| B6 | proxy | 0.034891 | 0.009210 | 0.018406 | 0.007275 | 0.041311 | 16/20 | 0.1212 |
| B7 | proxy | 0.034414 | 0.009354 | 0.018259 | 0.006802 | 0.040435 | 20/20 | 0.1685 |

S5 (5 starts; shared data terms vs proxy): state −4.1 / −4.1 / −10.0 / −1.2 %; data_drive −5.4 / −5.7 / −6.9 / −6.3 %;
drop +5.7 / +4.5 / +4.1 / +4.9 % (B4 / B5 / B6 / B7). The full losses are not comparable across modes (state adds
three TF mRNA series; data_drive removes the TF data from the loss).

Readings:
- The 20-start B4 state run reproduces the 5-start value (0.048021, 18/20 starts at the best): on B4 five starts were
  enough for state, and the −4.06 % on the shared set holds. On B5/B6 five starts did not reliably find the best state
  minimum (N32 runs), so the S5 state figures there depend on the minimum found.
- The proxy reproduces its NVD best on all four models with 15–20 of 20 starts.
- Both model-faithful modes (state, data_drive) fit the shared observations better than the proxy on every model,
  mostly in mRNA (−7 to −19 %); drop is worse everywhere (+4 to +6 %): TF input matters for the mRNA fit.
- `c_k[ABL2]` depends strongly on the mode (B4: 0.18 proxy, 0.12 state, 0.050 data_drive, 0.049 drop): the proxy's
  ABL2 → ABL2 self-feedback (N31) inflates it. Its identifiability under each mode is a milestone-profile question.
- tf_scale sits at its upper bound (5) under proxy, state and data_drive.
- In state and data_drive the TFOpt α enters (each edge keeps its own TF column); under the proxy α is cancelled by the
  row normalisation (N31).

## Proposed default (for the v0.7.0 freeze proposal)

Replace the proxy (a model-definition defect, DECISIONS_N31 1). Candidate default **"state"**: it is the thesis model
(a TF regulates transcription through its own protein, which is a state), needs no choice of measurement, keeps the
TF data in the loss, and fits better than the proxy on every model (−1.2 to −10 %). "data_drive" (mRNA) is the
alternative: it fits a little better on B4, B5, B7 and is consistent with how TFOpt built a TF's activity when the TF
has no protein series (TFOpt 0.2.0: protein row, else mRNA; the B4–B7 TFs NKX3-1, NR1H3, TP53 have only mRNA), but it
turns data into inputs. Not proposed: drop (worse everywhere).

Confirmation required before the freeze (E3, on KinOpt 0.11.0 / TFOpt 0.2.0): proxy, state and data_drive on B4–B7 with
20 starts each (more if 20 do not reach the best minimum twice on B5/B6), compared on the shared set, and their
milestone profiles (`c_k[ABL2]` and tf_scale labels).
