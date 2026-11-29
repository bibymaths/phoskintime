"""POOLING_GENERAL 2b: the exact Hessian of an ODE objective needs second derivatives through the solve. The default
adjoint cannot be differentiated twice; ``adjoint="forward"`` (diffrax ForwardMode) gives the same value and first
derivatives, and its Hessian agrees with finite differences of the default gradient."""
from __future__ import annotations

import numpy as np
import pytest

from tests.dummy_fixtures import networkmodel_dummy_frames


def _objective(adjoint):
    from networkmodel.backend import DiffraxSolverConfig, detect_data_mode, ensure_jax_float64, make_simple_objective
    from networkmodel.cache import prepare_fast_loss_data

    ensure_jax_float64()
    idx, prot, rna, pho, times = networkmodel_dummy_frames()
    data = prepare_fast_loss_data(idx, prot, rna, pho, times)
    kw = {} if adjoint is None else {"adjoint": adjoint}
    return make_simple_objective(data, detect_data_mode(loss_data=data), times,
                                 y0=np.ones(6), networkmodel_layout=True,
                                 solver_config=DiffraxSolverConfig(rtol=1e-10, atol=1e-10), **kw)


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
