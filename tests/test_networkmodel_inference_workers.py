from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

import networkmodel.BayesianInference as bi
from networkmodel.BayesianInference import InferenceContext
import networkmodel.PosteriorObjective as po
from networkmodel.backend import DataMode
from networkmodel.sensitivity import compute_bounds


def _mode() -> DataMode:
    return DataMode(("protein",), "protein", False, True, False)


def _ctx(tmp_path) -> InferenceContext:
    return InferenceContext(
        objective_fun=lambda x: jnp.sum(jnp.asarray(x) ** 2),
        theta0=np.asarray([-0.5, 0.0, 2.0]),
        lower=np.asarray([-1.0, -0.25, 1.0]),
        upper=np.asarray([1.0, 0.25, 3.0]),
        mode=_mode(),
        output_dir=tmp_path,
        parameter_names=("c_k", "A_i", "tf_scale"),
        maxiter=2,
        tol=1e-5,
    )


def test_profile_likelihood_standalone_processes_merges_worker_outputs(tmp_path, monkeypatch):
    (tmp_path / "model_spec").mkdir()
    (tmp_path / "model_spec" / "spec.json").write_text("{}")

    class FakeProfileProcess:
        def __init__(self, cmd, stdout=None, stderr=None, cwd=None, env=None):
            self.cmd = cmd
            self.returncode = None
            self.pid = 1234
            self.param_idx = int(cmd[cmd.index("--parameter-index") + 1]) if "--parameter-index" in cmd else -1

        def poll(self):
            if self.returncode is None and self.param_idx < 0:  # data-only reference worker (C1 item 1)
                (tmp_path / "profiles" / "profile_reference.json").write_text(json.dumps({"f_ref": 1.0}))
                self.returncode = 0
            if self.returncode is None:
                worker_dir = tmp_path / "profile_workers" / f"param_{self.param_idx:04d}"
                csv_path = worker_dir / f"profile_likelihood_param_{self.param_idx}.csv"
                pd.DataFrame(
                    {
                        "parameter_name": [f"param_{self.param_idx}"],
                        "parameter_index": [self.param_idx],
                        "grid_value": [0.25],
                        "objective_value": [1.5 + self.param_idx],
                        "success": [True],
                    }
                ).to_csv(csv_path, index=False)
                (worker_dir / "profile_status.json").write_text(
                    json.dumps(
                        {
                            "parameter_index": self.param_idx,
                            "success": True,
                            "state": "done",
                            "failure_reason": "",
                            "result_csv": str(csv_path),
                        }
                    )
                )
                self.returncode = 0
            return self.returncode

    monkeypatch.setattr(bi.subprocess, "Popen", FakeProfileProcess)
    result = bi.run_profile_likelihood_standalone_processes(
        run_dir=tmp_path,
        parameter_indices=[0, 2],
        grid_size=2,
        max_workers=2,
    )

    assert (tmp_path / "profiles" / "profile_likelihood_summary.csv").exists()
    assert (tmp_path / "profiles" / "profile_worker_status.csv").exists()
    assert set(result["summary"]["parameter_index"]) == {0, 2}
    assert result["reference"] == {"f_ref": 1.0}
    assert result["summary"]["delta_objective"].tolist() == pytest.approx([0.5, 2.5])
    assert result["summary"].loc[result["summary"]["parameter_index"] == 2, "objective_value"].iloc[0] == pytest.approx(
        3.5)


def test_rebuild_uses_preprocessed_network_instead_of_original(tmp_path):
    original = pd.DataFrame({"protein": ["B", "C"], "psite": ["S1", "S2"], "kinase": ["A", "X"], "alpha": [1.0, 1.0]})
    pruned = pd.DataFrame({"protein": ["B"], "psite": ["S1"], "kinase": ["A"], "alpha": [1.0]})
    pruned_path = tmp_path / "pruned_network_for_workers.csv"
    pruned.to_csv(pruned_path, index=False)

    loaded = po.kinase_network_for_rebuild(original.copy(), {"preprocessed_kinase_net": str(pruned_path)})

    assert loaded.reset_index(drop=True).equals(pruned)


def test_rebuild_uses_original_network_without_preprocessed_path():
    original = pd.DataFrame({"protein": ["B"], "psite": ["S1"], "kinase": ["A"], "alpha": [1.0]})
    assert po.kinase_network_for_rebuild(original.copy(), {}).equals(original)


def test_rebuild_missing_preprocessed_network_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        po.kinase_network_for_rebuild(pd.DataFrame(), {"preprocessed_kinase_net": str(tmp_path / "nope.csv")})


def test_param_names_pad_truncate_and_generate_defaults():
    assert bi._param_names(2, None) == ["param_0", "param_1"]
    assert bi._param_names(3, ["a"]) == ["a", "param_1", "param_2"]
    assert bi._param_names(2, ["a", "b", "c"]) == ["a", "b"]


def test_sensitivity_compute_bounds_signed_and_nonnegative_parameters():
    problem = compute_bounds(
        {
            "c_k": np.asarray([-2.0, 0.0]),
            "A_i": np.asarray([2.0, 0.0]),
            "B_i": np.asarray([3.0]),
            "C_i": np.asarray([4.0]),
            "D_i": np.asarray([5.0]),
            "Dp_i": np.asarray([6.0]),
            "E_i": np.asarray([7.0]),
            "tf_scale": 0.0,
        },
        perturbation=0.5,
    )
    bounds = dict(zip(problem["names"], problem["bounds"]))
    assert bounds["c_k_0"][0] < 0.0
    assert bounds["c_k_1"] == pytest.approx([-0.01, 0.01])
    for name in ["A_i_0", "A_i_1", "B_i_0", "C_i_0", "D_i_0", "Dp_i_0", "E_i_0", "tf_scale"]:
        assert bounds[name][0] >= 0.0
    assert bounds["A_i_1"] == pytest.approx([0.0, 0.01])
    assert all(ub > lb for lb, ub in problem["bounds"])


def test_inference_modules_import_without_running_heavy_workflows():
    import networkmodel.BayesianInference  # noqa: F401
    import networkmodel.PosteriorObjective  # noqa: F401
    import networkmodel.ProfileWorker  # noqa: F401
