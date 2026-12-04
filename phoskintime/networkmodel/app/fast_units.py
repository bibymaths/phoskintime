"""Fast loading of a model by sbmlsim in the Explorer's simulation process.

When sbmlsim loads a model it reads the unit of every reaction's rate with libSBML's
``KineticLaw.getDerivedUnitDefinition``. The first such call makes libSBML analyse the units of the whole model, its
assignment rules included, which for a network model with hundreds of input drives takes minutes (about 130 s for a
TNBC run, longer when the drives' rules are larger); the compilation by the engine itself takes under a second.

In SBML Level 3 the unit of a kinetic law is defined: the model's extent unit per its time unit. ``install()`` makes
``KineticLaw.getDerivedUnitDefinition`` return that unit when the model declares both, without the analysis, and
falls back to libSBML's own derivation otherwise. Simulation results do not depend on it (the units only label the
values sbmlsim reports); the Explorer never reports reaction rates. Only the process that calls ``install()`` is
affected: the Explorer's simulation process.
"""
from __future__ import annotations

_ORIGINAL = None


def _units_of(model, uid: str, exponent: int, out) -> bool:
    """Add the units of ``uid`` (a unit definition of the model or a base unit kind) to ``out``, raised to ``exponent``."""
    import libsbml

    udef = model.getUnitDefinition(uid)
    if udef is not None:
        for k in range(udef.getNumUnits()):
            u = udef.getUnit(k).clone()
            u.setExponent(u.getExponent() * exponent)
            out.addUnit(u)
        return True
    kind = libsbml.UnitKind_forName(uid)
    if kind == libsbml.UNIT_KIND_INVALID:
        return False
    u = libsbml.Unit(model.getLevel(), model.getVersion())
    u.setKind(kind); u.setExponent(exponent); u.setScale(0); u.setMultiplier(1.0)
    out.addUnit(u)
    return True


def rate_unit(kinetic_law):
    """The unit of a kinetic law from its model's extent and time units (SBML Level 3), or libSBML's derivation."""
    import libsbml

    model = kinetic_law.getModel()
    if model is not None and model.getLevel() >= 3 and model.isSetExtentUnits() and model.isSetTimeUnits():
        out = libsbml.UnitDefinition(model.getLevel(), model.getVersion())
        if _units_of(model, model.getExtentUnits(), 1, out) and _units_of(model, model.getTimeUnits(), -1, out):
            libsbml.UnitDefinition.simplify(out)
            return out
    return _ORIGINAL(kinetic_law)


def install() -> None:
    """Use ``rate_unit`` for every kinetic law in this process (idempotent)."""
    global _ORIGINAL
    import libsbml

    if _ORIGINAL is None:
        _ORIGINAL = libsbml.KineticLaw.getDerivedUnitDefinition
        libsbml.KineticLaw.getDerivedUnitDefinition = rate_unit
