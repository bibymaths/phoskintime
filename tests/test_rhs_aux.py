"""TIME_RESOLVED_EXPORT §1/§5a: the RHS intermediates come from one function, rhs_aux(t, y, args), which rhs() calls.

rhs_aux returns K_raw (per kinase), Kt = c_k·K_raw, S_all = W @ Kt (per site), P_vec (driver activity per protein),
TF_inputs (per protein) and synth (effective synthesis A_eff,i(t) per protein). The test recomputes each quantity
independently in numpy (the same formulas the RHS documents) and checks rhs_aux against it (<= 1e-15 scaled), and
checks that rhs() is built from these quantities: dy[R_i] = synth_i - B_i·R_i for every protein and model.
"""
import numpy as np
import pytest

from tests.test_rhs_parity import KIN_GRID, _make_sys, _random_params

TOL = 1e-15
MODELS = [0, 1, 2, 4]


def _reference_aux(model_id, sys, par, t, y):
    from networkmodel.kinase_drive import KinaseDrive

    idx = sys.idx
    K = KinaseDrive(sys.kin.grid, sys.kin.Kmat).evaluate(float(t))
    Kt = K * par["c_k"]
    S = sys.W_global.toarray() @ Kt
    P = np.zeros(idx.N)
    for i, p in enumerate(idx.proteins):
        if p in idx.k2i:
            P[i] = Kt[idx.k2i[p]]
        elif model_id == 2:
            P[i] = y[idx.offset_y[i] + 1: idx.offset_y[i] + 1 + idx.n_states[i]].sum()
        else:
            P[i] = y[idx.offset_y[i] + 1: idx.offset_y[i] + 2 + idx.n_sites[i]].sum()
    TF = (sys.tf_mat.toarray() @ P) / np.maximum(sys.tf_deg, 1e-12)
    u = TF / (1.0 + np.abs(TF))
    ts = float(par["tf_scale"])
    synth = np.where(u >= 0.0, par["A_i"] * (1.0 + (ts * u) / (1.0 + u + 1e-6)), par["A_i"] / (1.0 + ts * np.abs(u)))
    return {"K_raw": K, "Kt": Kt, "S_all": S, "P_vec": P, "TF_inputs": TF, "synth": synth}


def _sys(model_id, rng):
    sys = _make_sys(2 if model_id == 2 else 0, rng)  # model 4 has the distributive state layout
    return sys


def _close(got, ref):
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    assert got.shape == ref.shape
    scale = max(float(np.max(np.abs(ref))) if ref.size else 0.0, 1e-300)
    return float(np.max(np.abs(got - ref)) / scale) if ref.size else 0.0


@pytest.mark.xfail(strict=True, reason="M0.2 rhs_aux")
@pytest.mark.parametrize("model_id", MODELS, ids=["distributive", "sequential", "combinatorial", "saturation"])
def test_rhs_aux_reproduces_rhs_intermediates(model_id, monkeypatch):
    import jax.numpy as jnp

    import networkmodel.config as nm_config
    from networkmodel.backend import ensure_jax_float64, make_networkmodel_rhs

    ensure_jax_float64()
    monkeypatch.setattr(nm_config, "MODEL", model_id)
    rng = np.random.default_rng(20261128 + model_id)
    sys = _sys(model_id, rng)
    rhs = make_networkmodel_rhs(sys)
    aux = rhs.rhs_aux
    times = list(KIN_GRID) + list(rng.uniform(0.0, 20.0, 10))
    for t in times:
        par = _random_params(sys, rng)
        y = rng.uniform(0.0, 2.0, sys.idx.state_dim)
        args = {k: jnp.asarray(v) for k, v in par.items()}
        got = aux(jnp.float64(t), jnp.asarray(y), args)
        ref = _reference_aux(model_id, sys, par, t, y)
        assert set(got) >= set(ref), sorted(set(ref) - set(got))
        for key in ref:
            assert _close(got[key], ref[key]) <= TOL, (key, t)
        dy = np.asarray(rhs(jnp.float64(t), jnp.asarray(y), args))
        off = np.asarray(sys.idx.offset_y)
        R = y[off]
        expect = np.asarray(got["synth"]) - par["B_i"] * R
        assert np.array_equal(dy[off], expect), "rhs must use rhs_aux's synth for the mRNA equations"


@pytest.mark.xfail(strict=True, reason="M0.2 rhs_aux")
def test_rhs_aux_accepts_the_tuple_and_theta_argument_forms(monkeypatch):
    import jax.numpy as jnp

    import networkmodel.config as nm_config
    from networkmodel.backend import ensure_jax_float64, make_networkmodel_rhs

    ensure_jax_float64()
    monkeypatch.setattr(nm_config, "MODEL", 0)
    rng = np.random.default_rng(7)
    sys = _make_sys(0, rng)
    par = _random_params(sys, rng)
    y = jnp.asarray(rng.uniform(0.0, 2.0, sys.idx.state_dim))
    rhs = make_networkmodel_rhs(sys)
    tup = tuple(jnp.asarray(par[k]) for k in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i"))
    tup = tup + (jnp.asarray([par["tf_scale"]]),)
    a = rhs.rhs_aux(jnp.float64(3.0), y, tup)
    b = rhs.rhs_aux(jnp.float64(3.0), y, {k: jnp.asarray(v) for k, v in par.items()})
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
