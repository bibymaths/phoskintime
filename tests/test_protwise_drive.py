"""KNOWN_ISSUES P10: optional time-varying kinase drive for the protwise models ([ode] kinase_drive).

Under "kinopt" the phosphorylation rate of site j is S_j · u_j(t), u_j(t) = Σ_k α_jk K_k(t) / Σ_k α_jk, with K_k the
kinase's protein fold change divided by its first value (PCHIP, end values held). Under "constant" (default) nothing
changes.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GRID = np.array([0.0, 1.0, 2.0, 4.0])


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _ms_table(rows: dict, psite_rows: dict | None = None) -> pd.DataFrame:
    """MS table in input1 format: GeneID, Psite (empty = protein row), x1..xn."""
    recs = [{"GeneID": g, "Psite": np.nan, **{f"x{i + 1}": v for i, v in enumerate(vals)}} for g, vals in rows.items()]
    for (g, s), vals in (psite_rows or {}).items():
        recs.append({"GeneID": g, "Psite": s, **{f"x{i + 1}": v for i, v in enumerate(vals)}})
    return pd.DataFrame(recs)


def _alpha(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Gene", "Psite", "Kinase", "Alpha"])


def _inputs(alpha_rows, series, psite_rows=None, grid=GRID):
    from protwise.models.kinase_drive import ProtwiseDriveInputs

    return ProtwiseDriveInputs.from_tables(_alpha(alpha_rows), _ms_table(series, psite_rows), grid)


# K1 / first value = [1, 1.5, 2.5, 2.0]; K2 / first value = [1, 1, 0.5, 2.0]
K1 = [2.0, 3.0, 5.0, 4.0]
K2 = [0.5, 0.5, 0.25, 1.0]


# (a) -----------------------------------------------------------------------------------------------------------------
def test_u_from_alpha_and_two_kinase_series():
    import jax.numpy as jnp

    inp = _inputs([("G", "S1", "K1", 1.0), ("G", "S1", "K2", 3.0)], {"K1": K1, "K2": K2, "G": [1, 1, 1, 1]},
                  psite_rows={("K1", "S5"): [9.0, 9.0, 9.0, 9.0]})  # phospho rows are not kinase series
    drive, rep = inp.for_gene("G", ["S1"])
    assert drive is not None and rep["counts"]["sites_driven"] == 1
    assert drive.u(0.0)[0] == 1.0  # exactly: K_k(t0) = 1
    # hand computation at knots: u = (1·K1 + 3·K2) / 4
    assert drive.u(1.0)[0] == pytest.approx((1.5 + 3 * 1.0) / 4, abs=1e-14)
    assert drive.u(2.0)[0] == pytest.approx((2.5 + 3 * 0.5) / 4, abs=1e-14)
    assert drive.u(4.0)[0] == pytest.approx((2.0 + 3 * 2.0) / 4, abs=1e-14)
    # KinaseDrive "hold": the end values outside the knots
    assert drive.u(10.0)[0] == pytest.approx(drive.u(4.0)[0], abs=1e-14)
    assert drive.u(1e4)[0] == pytest.approx(2.0, abs=1e-14)
    assert drive.u(-1.0)[0] == pytest.approx(1.0, abs=1e-14)
    # the JAX evaluation (used in the RHS) equals the numpy one, also between knots
    for t in (0.0, 0.3, 1.0, 1.7, 3.2, 4.0, 7.0):
        assert float(drive.u(jnp.asarray(t), xp=jnp)[0]) == pytest.approx(float(drive.u(t)[0]), abs=1e-14)
    # between knots each K_k stays within its data range (monotone interpolation), so u stays within
    # [(min K1 + 3 min K2) / 4, (max K1 + 3 max K2) / 4]
    u = drive.u_many(np.linspace(0, 4, 41))[0]
    assert np.all(u >= (1.0 + 3 * 0.5) / 4 - 1e-12) and np.all(u <= (2.5 + 3 * 2.0) / 4 + 1e-12)


def test_alpha_names_are_matched_case_and_space_insensitively():
    inp = _inputs([(" g ", "S1 ", " k1", 2.0)], {"K1": K1})
    drive, rep = inp.for_gene("G", ["S1"])
    assert drive is not None
    assert drive.u(1.0)[0] == pytest.approx(1.5, abs=1e-14)


# (b) -----------------------------------------------------------------------------------------------------------------
def test_fallbacks_give_u_one_and_are_counted():
    alpha = [("G", "S1", "K1", 1.0),
             # S2: no edge
             ("G", "S3", "K1", 0.0), ("G", "S3", "K2", 0.0),  # Σα = 0
             ("G", "S4", "KX", 1.0),  # kinase without a protein series
             ("G", "S5", "K1", 1.0), ("G", "S5", "KX", 1.0),  # mixed: KX contributes K = 1
             ("G", "S6", "KZ", 1.0)]  # KZ's series is unusable (first value missing)
    inp = _inputs(alpha, {"K1": K1, "K2": K2, "KZ": [np.nan, 1.0, 2.0, 3.0]})
    assert inp.report["protein_series_unusable"] == ["KZ"]
    drive, rep = inp.for_gene("G", ["S1", "S2", "S3", "S4", "S5", "S6"])
    assert rep["sites_driven"] == ["S1", "S5"]
    assert rep["sites_no_edge"] == ["S2"]
    assert rep["sites_zero_alpha"] == ["S3"]
    assert rep["sites_no_kinase_series"] == ["S4", "S6"]
    assert rep["kinases_without_series"] == ["KX", "KZ"]
    assert rep["counts"] == {"sites": 6, "sites_driven": 2, "sites_no_edge": 1, "sites_zero_alpha": 1,
                             "sites_no_kinase_series": 2, "edges": 7, "edges_kinase_without_series": 3,
                             "kinases_without_series": 2}
    for t in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 100.0):
        u = drive.u(t)
        assert u[1] == 1.0 and u[2] == 1.0 and u[3] == 1.0 and u[5] == 1.0  # exactly constant
    # S5: (1·K1 + 1·1) / 2
    assert drive.u(2.0)[4] == pytest.approx((2.5 + 1.0) / 2, abs=1e-14)

    from protwise.models.kinase_drive import summarize_reports

    tot = summarize_reports({"G": rep, "H": None})
    assert tot["sites_no_edge"] == 1 and tot["sites_zero_alpha"] == 1 and tot["edges_kinase_without_series"] == 3


def test_gene_without_driven_site_returns_no_drive():
    inp = _inputs([("G", "S1", "KX", 1.0)], {"K1": K1})
    drive, rep = inp.for_gene("G", ["S1", "S2"])
    assert drive is None  # the caller then keeps the legacy constant RHS
    assert rep["counts"]["sites_no_kinase_series"] == 1 and rep["counts"]["sites_no_edge"] == 1


def test_negative_alpha_is_an_error_and_nonfinite_alpha_is_counted():
    with pytest.raises(ValueError, match="negative"):
        _inputs([("G", "S1", "K1", -0.5)], {"K1": K1})
    inp = _inputs([("G", "S1", "K1", np.nan), ("G", "S1", "K2", 1.0)], {"K1": K1, "K2": K2})
    assert inp.report["alpha_nonfinite_rows_set_to_zero"] == 1
    drive, _ = inp.for_gene("G", ["S1"])
    assert drive.u(2.0)[0] == pytest.approx(0.5, abs=1e-14)  # only K2 carries weight


# (c) -----------------------------------------------------------------------------------------------------------------
def _unit_drive(n):
    """A drive that is taken (W ≠ 0) but has u ≡ 1: every kinase series is constant."""
    sites = [f"S{i + 1}" for i in range(n)]
    inp = _inputs([("G", s, "K1", 1.0) for s in sites] + [("G", s, "K2", 0.5) for s in sites],
                  {"K1": [2.0] * 4, "K2": [0.3] * 4})
    drive, _ = inp.for_gene("G", sites)
    assert drive is not None
    return drive


def _state_dim(model, n):
    return 2 + ((1 << n) - 1 if model == "randmod" else n)


@pytest.mark.parametrize("model", ["distmod", "protwise", "succmod", "randmod"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_driven_rhs_with_unit_drive_equals_constant_rhs(model, n):
    import jax.numpy as jnp

    from config.constants import get_num_params
    from protwise.models.diffrax_solver import make_local_model_rhs

    const = make_local_model_rhs(model, n)
    assert make_local_model_rhs(model, n, None) is const  # the default path is the legacy cached RHS
    drive = _unit_drive(n)
    driven = make_local_model_rhs(model, n, drive)
    assert driven is not const
    assert make_local_model_rhs(model, n, drive) is driven  # cached per drive (jit cache reuse)
    rng = np.random.default_rng(10 * n + len(model))
    for _ in range(5):
        y = jnp.asarray(rng.uniform(0.05, 3.0, _state_dim(model, n)))
        p = jnp.asarray(rng.uniform(0.01, 5.0, get_num_params(model, n)))
        # between knots the Hermite basis sums to 1 only up to rounding, so u = 1 ± O(1e-16) there
        t = float(rng.uniform(0.0, 10.0))
        np.testing.assert_allclose(np.asarray(driven(t, y, p)), np.asarray(const(t, y, p)), rtol=1e-14, atol=1e-14)
        # at the knots and outside them (held) u is exactly 1 and the two RHS are bitwise equal
        for t in (0.0, 1.0, 2.0, 4.0, 100.0):
            np.testing.assert_array_equal(np.asarray(driven(t, y, p)), np.asarray(const(t, y, p)))


@pytest.mark.parametrize("model", ["distmod", "succmod", "randmod"])
def test_driven_rhs_scales_only_the_phosphorylation_rates(model):
    import jax.numpy as jnp

    from config.constants import get_num_params
    from protwise.models.diffrax_solver import make_local_model_rhs

    n = 2
    inp = _inputs([("G", "S1", "K1", 1.0), ("G", "S2", "K1", 1.0), ("G", "S2", "K2", 3.0)], {"K1": K1, "K2": K2})
    drive, _ = inp.for_gene("G", ["S1", "S2"])
    const, driven = make_local_model_rhs(model, n), make_local_model_rhs(model, n, drive)
    rng = np.random.default_rng(3)
    y = jnp.asarray(rng.uniform(0.05, 3.0, _state_dim(model, n)))
    p = rng.uniform(0.01, 5.0, get_num_params(model, n))
    for t in (0.0, 0.7, 1.0, 2.5, 4.0, 50.0):
        q = p.copy()
        q[4:4 + n] *= drive.u(t)
        np.testing.assert_allclose(np.asarray(driven(t, y, jnp.asarray(p))), np.asarray(const(t, y, jnp.asarray(q))),
                                   rtol=1e-13, atol=1e-13)


def test_steady_state_initial_condition_is_stationary_for_the_driven_model_at_t0():
    """The steady state is computed with u = 1 (constant RHS); since u(t0) = 1 it is stationary for the driven RHS."""
    import jax.numpy as jnp

    from protwise.models.diffrax_solver import make_local_model_rhs
    from protwise.steady.initdata import InitialCondition

    inp = _inputs([("G", "S1", "K1", 1.0), ("G", "S2", "K2", 1.0)], {"K1": K1, "K2": K2})
    drive, _ = inp.for_gene("G", ["S1", "S2"])
    ic = InitialCondition("G", "distmod", 2, np.full((1, 4), np.nan), np.full((2, 4), np.nan), policy="steady_state")
    p = jnp.asarray([0.6, 0.3, 0.5, 0.2, 0.4, 0.8, 0.1, 0.3])
    y0 = ic(p)
    dy = np.asarray(make_local_model_rhs("distmod", 2, drive)(0.0, y0, p))
    np.testing.assert_allclose(dy, 0.0, atol=1e-12)


def test_solve_with_unit_drive_matches_legacy_solve():
    from protwise.models.diffrax_solver import solve_protwise_ode

    p = np.array([1.0, 0.5, 0.5, 0.2, 0.6, 0.5])
    y0 = [1.0, 1.0, 0.3]
    t = [0.0, 0.5, 1.0, 2.0, 4.0]
    sol_a, flat_a = solve_protwise_ode(p, y0, 1, t, model_name="distmod", rna_times=[1.0, 4.0])
    sol_b, flat_b = solve_protwise_ode(p, y0, 1, t, model_name="distmod", rna_times=[1.0, 4.0], drive=_unit_drive(1))
    np.testing.assert_allclose(sol_b, sol_a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(flat_b, flat_a, rtol=1e-12, atol=1e-12)


# (d) -----------------------------------------------------------------------------------------------------------------
def test_option_default_and_validation():
    from protwise.models.kinase_drive import DEFAULT_KINASE_DRIVE, KINASE_DRIVE_OPTIONS, parse_kinase_drive

    assert DEFAULT_KINASE_DRIVE == "constant"
    assert KINASE_DRIVE_OPTIONS == ("constant", "kinopt")
    assert parse_kinase_drive({}) == "constant"
    assert parse_kinase_drive(None) == "constant"
    assert parse_kinase_drive({"kinase_drive": "constant"}) == "constant"
    assert parse_kinase_drive({"kinase_drive": "kinopt"}) == "kinopt"
    for bad in ("networkmodel", "", "pchip", 1, None, True):
        with pytest.raises(ValueError, match="kinase_drive"):
            parse_kinase_drive({"kinase_drive": bad})


def test_shipped_config_keeps_the_legacy_default():
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text())
    assert cfg["ode"]["kinase_drive"] == "constant"
