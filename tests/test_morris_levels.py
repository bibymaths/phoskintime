"""The run's Morris analysis reads its design with the design's own number of levels, on both engines: on an invented
linear response the elementary effect of a parameter is its slope times the width of its bounds."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from phoskintime.networkmodel.uncertainty import sensitivity as SA
from tests import cov_analysis_helpers as H

SLOPES = np.array([3.0, -1.5, 0.25])
PARAMS = {"A_i": np.array([1.0, 2.0]), "tf_scale": 0.5}


@pytest.mark.parametrize("levels", [6, 40])  # 4, SALib's default, would not tell
@pytest.mark.parametrize("backend", ["sbmlsim", "core"])
def test_mu_star_of_a_linear_response_is_slope_times_range(tmp_path, monkeypatch, backend, levels):
    if backend == "core":
        pytest.importorskip("phoskintime_core")
    rc = SimpleNamespace(SEED=1, SENSITIVITY_TRAJECTORIES=5, SENSITIVITY_LEVELS=levels, SENSITIVITY_PERTURBATION=0.2,
                         SENSITIVITY_TOP_CURVES=0, TIME_POINTS_PROTEIN=None, TIME_POINTS_RNA=None,
                         TIME_POINTS_PHOSPHO=None)
    monkeypatch.setattr(SA._run_config, "of", lambda obj=None: rc)
    monkeypatch.setattr(SA, "_worker_simulation", lambda task: (task[0], float(SLOPES @ task[1]), None, None, None))
    monkeypatch.setattr(SA, "ThreadPoolExecutor", H.SyncExecutor)
    monkeypatch.setattr(SA, "_plot_sensitivity_indices", lambda *a, **k: None)
    monkeypatch.setattr(SA, "_plot_perturbation_cloud", lambda *a, **k: None)

    table = SA.run_sensitivity_analysis(SimpleNamespace(backend=backend), None, PARAMS, tmp_path)

    bounds = np.asarray(SA.compute_bounds(PARAMS, perturbation=0.2)["bounds"])
    effect = SLOPES * (bounds[:, 1] - bounds[:, 0])
    table = table.set_index("Parameter").loc[["A_i_0", "A_i_1", "tf_scale"]]
    np.testing.assert_allclose(table["mu_star"], np.abs(effect), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["mu"], effect, rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["sigma"], 0.0, rtol=0, atol=1e-12)
