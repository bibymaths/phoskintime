"""Exports of a finished run to exchange formats (``phoskintime export <format> ...``).

- ``sbml``: the fitted model as SBML (every model family; the reaction plan is checked against the JAX RHS).
- ``petab``: a PEtab v1 problem (SBML, observables, measurements, parameters) for AMICI / pyPESTO
  (validation/petab/compare_amici.py).
"""
from __future__ import annotations

#: name -> (module, one-line description)
EXPORTS = {
    "sbml": ("networkmodel.exchange.sbml", "The fitted model as SBML, checked against the JAX right-hand side."),
    "petab": ("networkmodel.exchange.petab", "A PEtab v1 problem for AMICI/pyPESTO (validation/petab)."),
}


def run_export(name: str, argv=(), **kwargs) -> int:
    """Run the export ``name`` (a key of `EXPORTS`) with its options; returns the exit code."""
    from networkmodel.analysis import run_module

    if name not in EXPORTS:
        raise KeyError(f"unknown export {name!r}; known: {', '.join(EXPORTS)}")
    return run_module(EXPORTS[name][0], argv, **kwargs)
