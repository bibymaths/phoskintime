"""POOLING_GENERAL 2b: the exact Hessian of an ODE objective needs second derivatives through the solve. The default
adjoint cannot be differentiated twice; ``adjoint="forward"`` (diffrax ForwardMode) gives the same value and first
derivatives, and its Hessian agrees with finite differences of the default gradient."""
from __future__ import annotations

import numpy as np
import pytest

from tests.dummy_fixtures import DummyNetworkIndex, NETWORK_TIME_POINTS, networkmodel_dummy_frames


def _objective(adjoint):
    from networkmodel.backend import DiffraxSolverConfig, detect_data_mode, ensure_jax_float64, make_simple_objective
    from networkmodel.cache import prepare_fast_loss_data

    ensure_jax_float64()
    prot, rna, pho = networkmodel_dummy_frames()
    data = prepare_fast_loss_data(DummyNetworkIndex(), prot, rna, pho, NETWORK_TIME_POINTS)
    kw = {} if adjoint is None else {"adjoint": adjoint}
    return make_simple_objective(data, detect_data_mode(loss_data=data), NETWORK_TIME_POINTS,
                                 y0=np.ones(6), networkmodel_layout=True,
                                 solver_config=DiffraxSolverConfig(rtol=1e-10, atol=1e-10), **kw)


@pytest.mark.xfail(strict=True, reason="POOLING_GENERAL: no second-order objective yet")
def test_forward_adjoint_gives_the_exact_hessian():
    import jax
    import jax.numpy as jnp

    f, f2 = _objective(None), _objective("forward")
    x = jnp.asarray([0.1, -0.3])
    assert float(f2(x)) == float(f(x))
    g = jax.grad(f)
    np.testing.assert_allclose(np.asarray(jax.jacfwd(f2)(x)), np.asarray(g(x)), rtol=1e-6)
    H = np.asarray(jax.jit(jax.jacfwd(jax.jacfwd(f2)))(x))
    h = 1e-5
    fd = np.stack([(np.asarray(g(x + h * e)) - np.asarray(g(x - h * e))) / (2 * h) for e in np.eye(2)], axis=1)
    np.testing.assert_allclose(H, fd, rtol=1e-3, atol=1e-7)


@pytest.mark.xfail(strict=True, reason="POOLING_GENERAL: ln_variances has no forward-mode derivatives yet")
def test_ln_variances_forward_matches_reverse():
    import jax.numpy as jnp

    from networkmodel.empirical_bayes import ln_variances

    A = jnp.asarray([[3.0, 1.0], [1.0, 2.0]])
    f = lambda z: z @ A @ z  # noqa: E731
    kw = dict(ln_theta=lambda z: z, members=np.arange(2), free=np.ones(2, bool), kappa=0.5)
    rev = ln_variances(f, np.zeros(2), **kw)
    for method in ("hessian", "cg"):
        np.testing.assert_allclose(ln_variances(f, np.zeros(2), derivatives="forward", method=method, **kw), rev,
                                   rtol=1e-10)
