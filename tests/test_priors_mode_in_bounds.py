"""V28: where the modes of the shipped likelihood-mode prior lie.

The prior is lognormal(ln c, w²) with w = (ln max − ln min)/4 and c the geometric middle of the bounds. Its density on
ln θ has its mode at c (inside the bounds). Its density on θ, which `Prior.neg_log_density` uses in likelihood mode
(the 1/θ Jacobian), has its mode at c·exp(−w²), which lies above the lower bound only if ln(max/min) <= 8: with bounds
five decades apart (ln ratio 11.5) it is below it, and the MAP sits at the lower bound (V28). LK-2 (`bayes.py`) and
the PEtab parameter-scale prior use the density on ln θ.
"""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["A_i[X]", "B_i[X]", "C_i[X]", "D_i[X]", "E_i[X]", "c_k[K]", "tf_scale", "Dp_i[X_S_1]", "lambda_kin"]


def _rows(decades):
    from networkmodel.priors import load_spec, resolve

    spec = load_spec(ROOT / "priors_likelihood.toml")
    lo = np.full(len(NAMES), 10.0 ** -decades[0])
    hi = np.full(len(NAMES), 10.0 ** decades[1])
    hi[-1], lo[-1] = 1.0, 1e-6
    prior = resolve(spec, NAMES, lo, hi, kinopt_beta={"K": 0.5})
    return [r for r in prior.rows if r["family"] == "lognormal"], lo, hi


def test_the_mode_on_the_log_scale_is_the_centre_inside_the_bounds():
    rows, lo, hi = _rows((3, 2))
    names = [n for n in NAMES]
    for r in rows:
        j = names.index(r["parameter"])
        assert lo[j] <= r["center"] <= hi[j], r["parameter"]


@pytest.mark.xfail(strict=True, reason="V28: the density on theta (with the 1/theta Jacobian) has its mode at "
                                       "c*exp(-w^2), below the lower bound for bounds five decades apart")
def test_the_mode_on_theta_is_inside_the_bounds():
    rows, lo, hi = _rows((3, 2))
    names = [n for n in NAMES]
    for r in rows:
        j = names.index(r["parameter"])
        mode = r["center"] * np.exp(-r["width"] ** 2)
        assert lo[j] <= mode <= hi[j], (r["parameter"], mode)


def test_the_theta_mode_is_inside_the_bounds_only_for_narrow_bounds():
    """ln(max/min) <= 8 is the condition (analytic): two decades pass, five fail."""
    rows, lo, hi = _rows((1, 1))  # ln ratio 4.6
    names = [n for n in NAMES]
    assert all(lo[names.index(r["parameter"])] <= r["center"] * np.exp(-r["width"] ** 2) for r in rows)
