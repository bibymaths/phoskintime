# What is a model?

## In plain words

A model here is a **bookkeeping of molecules over time**. For every protein in your network it keeps a few numbers:
how much mRNA there is, how much unmodified protein, and how much of each phosphorylated form. Then it states, for
every number, what makes it go up and what makes it go down. That is all.

Written as mathematics, such a bookkeeping is a set of **ordinary differential equations** (ODEs): one equation per
number, saying how fast it changes right now. A computer **simulates** the model by stepping forward in time.

Each arrow has a **rate constant**, a speed. You usually do not know the speeds. **Fitting** means: let the computer
search for speeds that make the simulation match your measured time series.

## One protein

```mermaid
flowchart LR
    S0(( )) -->|"transcription<br/>synth"| R["mRNA R"]
    R -->|"decay B"| X0(( ))
    R -.->|"translation C"| P["protein P<br/>(unmodified)"]
    P -->|"decay D"| X1(( ))
    P -->|"phosphorylation<br/>S"| X["phospho form X"]
    X -->|"dephosphorylation<br/>E"| P
    X -->|"decay D + Dp"| X2(( ))
```

- mRNA is made (`synth`) and decays (`B`).
- Each mRNA makes protein (`C`). Protein decays (`D`).
- Kinases turn protein into its phosphorylated form (`S`). Phosphatases turn it back (`E`).
- The phosphorylated form can decay a bit faster (`Dp` on top of `D`).

A protein with several sites has one `X` per site.

## The network around it

```mermaid
flowchart TD
    K["kinase activity<br/>(from its measured protein curve, times a gain c_k)"] -->|"weight"| S["S: phosphorylation rate of a site"]
    TF["transcription factor<br/>(its protein)"] -->|"weight, + or -"| SY["synth: transcription rate of a target gene"]
    S --> SITE["site on the substrate protein"]
    SY --> GENE["mRNA of the target gene"]
```

Two layers are coupled:

1. **Signalling (fast, minutes).** A kinase phosphorylates sites on other proteins.
2. **Gene regulation (slower, hours).** A transcription factor raises or lowers the mRNA production of its targets.

Which kinase acts on which site, and which TF on which gene, is **your input** (two network files). PhosKinTime does
not discover the wiring. It asks how fast the arrows are, given the wiring.

How strong each arrow is among its neighbours (the **weights**) is also an input. It comes from the companion tools
KinOpt and TFOpt, or is 1 for every arrow if you have none.

## What goes in as a fixed curve

The kinase activity is not simulated from first principles. PhosKinTime takes the **measured protein curve of each
kinase**, draws a smooth curve through it, and multiplies it by a fitted gain `c_k`. This is called the kinase
**drive**. A kinase's protein level is only a stand-in for its catalytic activity. Keep that in mind when you
interpret results.

## All values are fold changes

The model works with **fold changes**: each measured series is divided by its value at the first time point. So 1.0
means "same as at the start", 2.0 means "twice as much". Model states have no concentration unit. Time is in
**minutes**. Rate constants are per minute.

## The equations

For the default mechanism, called **distributive** (every site is modified independently), protein by protein:

\[
\begin{aligned}
\frac{dR}{dt} &= \mathrm{synth} - B\,R \\
\frac{dP}{dt} &= C\,R - D\,P - \sum_j S_j\,P + E \sum_j X_j \\
\frac{dX_j}{dt} &= S_j\,P - E\,X_j - (D + Dp_j)\,X_j
\end{aligned}
\]

The kinases enter through the site inflow:

\[
S_j = \sum_k W_{jk}\; c_k\, K_k(t)
\]

`W` holds the kinase-to-site weights, `K` is the kinase drive and `c_k` its gain.

The transcription factors enter through the synthesis rate. For a gene with TF input `x` (the weighted average of its
TFs' protein levels; negative weights mean repression), with \(q = x / (1 + |x|)\):

\[
\mathrm{synth} =
\begin{cases}
A\left(1 + \dfrac{s\,q}{1 + q}\right) & q \ge 0 \quad \text{(net activation)} \\[2ex]
\dfrac{A}{1 + s\,|q|} & q < 0 \quad \text{(net repression)}
\end{cases}
\]

`A` is the basal transcription rate and `s` is one global strength, `tf_scale`. The model file itself adds a tiny
number (1e-6) to a denominator to keep the arithmetic safe.

Reading one equation aloud: "the mRNA rises by what is synthesised, and falls in proportion to how much there is."

## Every parameter

| symbol | name in result files | meaning | one per |
|---|---|---|---|
| `A` | `A_i` | basal transcription rate | protein |
| `B` | `B_i` | mRNA decay rate | protein |
| `C` | `C_i` | translation rate | protein |
| `D` | `D_i` | protein decay rate | protein |
| `E` | `E_i` | dephosphorylation rate (shared by the protein's sites) | protein |
| `Dp` | `Dp_i` | extra decay of the phosphorylated form | site |
| `c_k` | `c_k` | kinase gain | kinase |
| `s` | `tf_scale` | strength of TF regulation | whole model |

A useful translation: a decay rate `k` in 1/min means a half-life of `0.693 / k` minutes.

## Other mechanisms

| mechanism | the idea | equations |
|---|---|---|
| distributive (default) | every site is modified on its own | [equations](../Documentation/equations/distributive.md) |
| sequential | sites are modified in residue order | [equations](../Documentation/equations/sequential.md) |
| combinatorial | every combination of sites is its own form; use only with few sites | [equations](../Documentation/equations/combinatorial.md) |
| saturation | translation and phosphorylation level off at high amounts | [equations](../Documentation/equations/saturation.md) |

Those equation pages are generated from the model files, so they are exactly what is simulated. More detail:
[Global network model](../Documentation/global/README.md).

Next: [Install from zero](install.md).
