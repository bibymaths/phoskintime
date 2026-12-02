"""Exports of a finished run to exchange formats (``phoskintime export <format> ...``).

- ``sbml``: the fitted model as SBML (the written SBML is checked against the reaction plan, verify_rhs). The command refuses runs
  with MODEL other than 0 (distributive); ``networkmodel.exchange.sbml.make_plan`` itself builds plans for every
  model family (0/1/2/4), which the PEtab export uses.
- ``petab``: a PEtab v1 problem (SBML, observables, measurements, parameters) for AMICI / pyPESTO
  (validation/petab/compare_amici.py).
"""
from __future__ import annotations

#: name -> (module, one-line description)
EXPORTS = {
    "sbml": ("networkmodel.exchange.sbml", "The fitted model as SBML, checked against its reaction plan."),
    "petab": ("networkmodel.exchange.petab", "A PEtab v1 problem for AMICI/pyPESTO (validation/petab)."),
}


def run_export(name: str, argv=(), **kwargs) -> int:
    """Run the export ``name`` (a key of `EXPORTS`) with its options; returns the exit code.

    The export runs as a ``python -m <module>`` subprocess through ``networkmodel.analysis.run_module``.

    Args:
        name (str): Export name, a key of ``EXPORTS``.
        argv: Command-line arguments for the export module.
        **kwargs: Passed to ``run_module`` (``cwd`` and ``subprocess.run`` options).

    Returns:
        int: Exit code of the subprocess.

    Raises:
        KeyError: If ``name`` is not a known export.
    """
    from networkmodel.analysis import run_module

    if name not in EXPORTS:
        raise KeyError(f"unknown export {name!r}; known: {', '.join(EXPORTS)}")
    return run_module(EXPORTS[name][0], argv, **kwargs)
