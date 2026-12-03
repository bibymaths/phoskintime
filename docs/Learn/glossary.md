# Glossary

| word | meaning |
|---|---|
| activity | how strongly an enzyme works right now; here approximated from protein curves |
| AMICI | a tool that simulates SBML models with fast derivatives |
| baseline | the first time point; fold changes are relative to it |
| bound | the smallest or largest value a parameter may take in the fit |
| bundle | one checksummed zip of a run (`.pkt.zip`) or experiment (`.pke.zip`) |
| COMBINE archive (OMEX) | a zip format that holds a model with its related files (`.omex`) |
| config.toml | the settings file of a run |
| converged | the search stopped because it could not improve further (possibly only locally) |
| data-only | computed with the prior switched off |
| dephosphorylation | removal of a phosphate group (by a phosphatase) |
| drive | the measured kinase curve that feeds the model |
| edge | one connection in a network, for example kinase to site |
| fit | searching parameter values that make the model match the data |
| fold change | value divided by the baseline value |
| identifiability | whether the data determine a parameter |
| kinase | an enzyme that adds phosphate groups |
| mechanism file | the TOML file with the reactions and rate laws |
| mRNA | messenger RNA, the template for protein |
| multistart | fitting several times from different starting values |
| objective | the number the fit makes small: the mismatch plus the prior |
| ODE | ordinary differential equation: how fast a quantity changes |
| parameter | a constant of the model, such as a rate |
| PEtab | a table format for describing a fitting problem |
| phosphosite | the position on a protein that gets phosphorylated, e.g. `Y_1172` |
| phosphorylation | addition of a phosphate group to a protein |
| posterior | probability of parameter values given data and prior |
| prior | an assumption about plausible parameter values, set before seeing the fit |
| profile likelihood | fix one parameter at many values, re-fit the rest, see how the fit worsens |
| PTM | post-translational modification of a protein, e.g. phosphorylation |
| rate constant | the speed of a reaction, per minute here |
| rate law | the formula of a reaction's speed |
| run | one execution of the fit with one config |
| SBML | Systems Biology Markup Language, the standard model file format |
| SBGN | Systems Biology Graphical Notation, standard diagrams |
| seed | the number that makes random choices repeatable |
| simulate | compute the model forward in time |
| species | in SBML: a quantity that changes |
| state | one number the model follows over time |
| synthesis rate (`synth`) | the current transcription rate of a gene |
| TF | transcription factor, a protein that regulates transcription |
| weight (α) | share of one regulator among those of a site or gene |
