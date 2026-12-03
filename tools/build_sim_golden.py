#!/usr/bin/env python3
"""Rebuild the golden files of the conformance suite (``phoskintime/networkmodel/sim/golden``, issue #96).

The models are the synthetic networks of every family used by the export tests (invented rates, no data); the
reference trajectories come from libroadrunner. Run only when the model's mathematics changes on purpose, and say so
in the commit: ``pixi run python tools/build_sim_golden.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TIMES = (0.0, 1.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0)


def main() -> int:
    import phoskintime.networkmodel.exchange.sbml as ex
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.sim import Experiment, Perturbation, load, write_spec
    from phoskintime.networkmodel.sim.conformance import GOLDEN, MODELS, simulate_roadrunner
    from phoskintime.networkmodel.sim.run import outputs
    from tests.test_export_petab import Sys

    GOLDEN.mkdir(exist_ok=True)
    experiments = [
        Experiment("timecourse", times=TIMES),
        Experiment("knockout_MAPK1", (Perturbation("knockout", "MAPK1"),), TIMES),
        Experiment("washout_EGFR", (Perturbation("inhibit", "EGFR", fraction=0.8, t_on=8.0, t_off=60.0),), TIMES),
        Experiment("no_MAPK1_to_EGFR_T693", (Perturbation("remove_edge", kinase="MAPK1", site="EGFR_T_693"),), TIMES),
        Experiment("pulse_EGFR", (Perturbation("pulse", "EGFR", t_off=15.0, tau=30.0),), TIMES),
        Experiment("knockdown_dose_EGFR", (Perturbation("knockdown", "EGFR", fraction=0.0),), TIMES,
                   scan=(0.0, 0.5, 1.0)),
    ]
    codes = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}
    for name in MODELS:
        s = Sys(codes[name])
        plan = ex.make_plan(s, s.p, model_code=codes[name])
        xml = GOLDEN / f"{name}.xml"
        res = sm.write_sbml(plan, s, xml, provenance={"network": "synthetic (invented rates)"})
        assert res["errors"] == 0, res
        model = load(xml)
        write_spec(experiments, GOLDEN / f"{name}.experiments.json")
        variables = outputs(model)
        frames = []
        for e in experiments:
            for scenario, values in simulate_roadrunner(model, e).items():
                t = np.asarray(sorted(set(e.times)))
                frames.append(pd.DataFrame({"scenario": scenario, "time": np.repeat(t, len(variables)),
                                            "variable": np.tile(variables, t.size), "value": values.ravel()}))
        pd.concat(frames).to_csv(GOLDEN / f"{name}.reference.csv", index=False, float_format="%.17g")
        print(name, "written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
