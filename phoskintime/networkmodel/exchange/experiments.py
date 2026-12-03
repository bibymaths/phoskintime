"""Simulation experiments and global sensitivity of a model in sbmlsim (R6, owner decision PHASE_FINAL_ADD4).

sbmlsim 0.63 neither reads nor writes SED-ML (owner decision 2026-12-02: describe the experiments as sbmlsim's own
simulations). Each experiment is an ``sbmlsim.simulation.Simulation`` written as JSON (``Simulation.to_dict``), which
sbmlsim reads back (``Simulation.from_dict``) and runs on the SBML model alone, with no PhosKinTime code:

- ``timecourse``: the model at its parameter values (θ̂ for a fitted run) at the observation times and on a dense grid;
- ``d5_<parameter>``: design D5 of T1.6 (``phoskintime.networkmodel.experiment_design``) as perturbations: each kinase inhibited
  to 50 % (``ck_<kinase>`` × 0.5) and each gene's transcription halved (``A_<gene>`` × 0.5), one simulation each, as
  a change of the parameter before the model is initialised.

``global_sensitivity`` runs a Morris or Sobol design of sbmlsim over parameters of the model (uniform within
± ``relative`` of their values) and returns the indices of the species amounts per time point
(``sbmlsim.sensitivity.indices``).

``run_experiment`` is what a reader of the archive does: load the JSON, simulate it in sbmlsim.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.24731998)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/experiments/)
    - Morris method ([Morris 1991](https://doi.org/10.1080/00401706.1991.10484804)):
      [docs](https://salib.readthedocs.io/en/latest/user_guide/basics.html)
    - Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.22812584)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

#: integrator settings of the experiments (as the parity checks)
TOLERANCES = {"relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}

RUN_SNIPPET = """\
import json
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

simulation = Simulation.from_dict(json.load(open("experiments/timecourse.json")))
simulator = Simulator()
simulator.set_integrator_settings(relative_tolerance=1e-10, absolute_tolerance=1e-12)
result = simulator.simulate("model.xml", simulation)   # result.columns, result.values
"""


def parameter_values(sbml_path) -> dict[str, float]:
    """The constant parameters of an SBML model and their values."""
    import libsbml

    model = libsbml.readSBMLFromFile(str(sbml_path)).getModel()
    return {p.getId(): float(p.getValue()) for p in model.getListOfParameters()
            if p.getConstant() and p.isSetValue()}


def timecourse(times, *, dense: int = 0):
    """A timecourse from 0 to the last time, output at ``times`` (and ``dense`` equidistant points when > 0).

    Returns:
        sbmlsim.simulation.Simulation: The simulation.
    """
    from sbmlsim.simulation import Simulation

    times = sorted({float(t) for t in times} | {0.0})
    if dense:
        end = times[-1]
        times = sorted(set(times) | {float(x) for x in np.linspace(0.0, end, int(dense) + 1)})
    return Simulation(end=times[-1], start=0.0, times=times)


def d5_simulations(sbml_path, times, *, kinases=None, genes=None, factor: float = 0.5) -> dict[str, Any]:
    """Design D5 as one simulation per perturbation: ``ck_<kinase>`` and ``A_<gene>`` times ``factor``.

    Args:
        sbml_path: The SBML model (its parameter values are the reference).
        times: Output times.
        kinases, genes: Restrict the perturbations (default: every ``ck_*`` and ``A_*`` parameter of the model).
        factor (float): The perturbation factor.

    Returns:
        dict[str, Simulation]: ``d5_<parameter>`` -> simulation.
    """
    from sbmlsim.simulation import Simulation

    vals = parameter_values(sbml_path)
    targets = [p for p in vals if (p.startswith("ck_") and (kinases is None or p[3:] in kinases))
               or (p.startswith("A_") and (genes is None or p[2:] in genes))]
    base = timecourse(times)
    return {f"d5_{p}": Simulation(end=base.end, start=0.0, times=list(base.times),
                                  preinit_changes={p: factor * vals[p]}) for p in sorted(targets)}


def write_simulation(simulation, path) -> Path:
    """Write a simulation as JSON (``Simulation.to_dict``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(simulation.to_dict(), indent=1), encoding="utf-8")
    return path


def run_experiment(sbml_path, json_path):
    """Read a simulation JSON and run it on the SBML model in sbmlsim (what a reader of the archive does).

    Returns:
        tuple[list[str], np.ndarray]: The columns and the values (time first).
    """
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    simulation = Simulation.from_dict(json.loads(Path(json_path).read_text(encoding="utf-8")))
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    result = simulator.simulate(Path(sbml_path), simulation)
    return list(result.columns), np.asarray(result.values, dtype=float)


def species_ids(sbml_path, *, boundary: bool = False) -> list[str]:
    """The species of an SBML model (without boundary species unless ``boundary``)."""
    import libsbml

    model = libsbml.readSBMLFromFile(str(sbml_path)).getModel()
    return [s.getId() for s in model.getListOfSpecies() if boundary or not s.getBoundaryCondition()]


def global_sensitivity(sbml_path, parameters, times, *, method: str = "morris", n: int = 16, relative: float = 0.5,
                       seed: int = 0, observables=None):
    """A global sensitivity analysis in sbmlsim.

    Each parameter is uniform in ``[1 - relative, 1 + relative]`` times its value in the model; the outputs are the
    amounts of ``observables`` (default: every species that is not a boundary species) at ``times``.

    Args:
        sbml_path: The SBML model.
        parameters (list[str]): Parameter ids.
        times: Output times.
        method (str): ``"morris"`` (``n`` trajectories, levels 4) or ``"sobol"`` (base sample ``n``, a power of two).
        n (int): See ``method``.
        relative (float): Half-width of the uniform range, relative to the value.
        seed (int): Seed of the design.
        observables (list[str] | None): Species ids.

    Returns:
        tuple[pandas.DataFrame, dict]: Long table (observable, parameter, time, index, value) and the record of the
        design (``Design.to_dict``), which reproduces its points.
    """
    import pandas as pd
    from sbmlsim.sensitivity import indices
    from sbmlsim.simulation import Scan
    from sbmlsim.simulation.observables import Formula
    from sbmlsim.simulation.sampling import designs
    from sbmlsim.simulation.sampling.distributions import Uniform
    from sbmlsim.simulator import Simulator

    sbml_path = Path(sbml_path)
    sim = timecourse(times)
    dist = {p: Uniform(relative=float(relative)) for p in parameters}
    if method == "morris":
        dim = designs.morris(dist, int(n), levels=4, seed=int(seed), model=sbml_path, simulation=sim)
        index_names = ("mu_star", "mu", "sigma")
    elif method == "sobol":
        dim = designs.sobol(dist, int(n), seed=int(seed), model=sbml_path, simulation=sim)
        index_names = ("ST", "S1", "ST_conf", "S1_conf")
    else:
        raise ValueError(f"method must be 'morris' or 'sobol', got {method!r}")
    obs_ids = list(observables) if observables is not None else species_ids(sbml_path)
    obs = [Formula(id=f"y_{s}", formula=s) for s in obs_ids]
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    result = simulator.run(sbml_path, Scan(simulation=sim, dimensions=(dim,)), obs)
    si = indices.morris(result) if method == "morris" else indices.sobol(result)
    rows = []
    for s in obs_ids:
        for name in index_names:
            key = f"y_{s}.{name}"
            if key not in si.ds:
                continue
            frame = si.to_dataframe(key)
            for param, row in frame.iterrows():
                for t, value in row.items():
                    rows.append({"observable": s, "parameter": str(param), "time": float(t), "index": name,
                                 "value": float(value)})
    design = dim.design.to_dict() if dim.design is not None else {}
    return pd.DataFrame(rows), design
