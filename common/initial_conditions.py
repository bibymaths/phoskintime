"""Steady states shared by the network model (T1.2 pre-equilibration, initial-condition reports).

The linear conditional steady state and the per-species initial-condition rules served the protwise models, removed
in v0.7.0.
"""
from __future__ import annotations

import numpy as np


# ---- nonlinear all-state steady state (T1.2 pre-equilibration) -------------------------------------------------

STEADY_STATE_TOL = 1e-8


def _stable(f, y, args):
    """All eigenvalues of df/dy at y have a negative real part (no gradient flows through the check).

    Args:
        f: Function ``f(y, args)``.
        y: State.
        args: Further arguments of ``f``.

    Returns:
        A JAX boolean scalar.
    """
    import jax
    import jax.numpy as jnp

    J = jax.lax.stop_gradient(jax.jacfwd(f)(jax.lax.stop_gradient(y), jax.lax.stop_gradient(args)))
    return jnp.max(jnp.linalg.eigvals(J).real) < 0.0


def nonlinear_steady_state(f, guess, args, *, tol: float = STEADY_STATE_TOL, max_steps: int = 100):
    """y* with f(y*, args) = 0, by Newton from ``guess``; gradients by the implicit function theorem
    (dy*/dargs = −(df/dy)⁻¹ df/dargs; optimistix ImplicitAdjoint), forward and reverse mode.

    Accepted only if max|f(y*)| <= tol, y* >= −tol and the rest point is stable; otherwise every entry is NaN.

    Args:
        f: Function ``f(y, args)`` whose root is sought (JAX-traceable).
        guess: Starting point (converted to float64).
        args: Further arguments of ``f``.
        tol (float): Acceptance tolerance on the residual and on negative states.
        max_steps (int): Maximum Newton steps.

    Returns:
        The steady state as a float64 JAX array, or an all-NaN array of the same shape.
    """
    import jax
    import jax.numpy as jnp
    import optimistix as optx

    guess = jnp.asarray(guess, dtype=jnp.float64)
    solution = optx.root_find(f, optx.Newton(rtol=1e-12, atol=1e-12), guess, args=args, max_steps=max_steps,
                              adjoint=optx.ImplicitAdjoint(), throw=False)
    y = solution.value
    resid = jax.lax.stop_gradient(f(y, args))
    ok = (jnp.max(jnp.abs(resid)) <= tol) & (jnp.min(jax.lax.stop_gradient(y)) >= -tol) & _stable(f, y, args)
    return jnp.where(ok, y, jnp.nan)


def steady_state_report(f, y, args) -> dict:
    """How close to rest y is: max |f|, smallest state, largest real part of the eigenvalues of df/dy.

    Args:
        f: Function ``f(y, args)``.
        y: State.
        args: Further arguments of ``f``.

    Returns:
        dict: ``max_abs_rate``, ``min_state`` and ``max_real_eigenvalue`` as floats.
    """
    import jax
    import jax.numpy as jnp

    y = jnp.asarray(y, dtype=jnp.float64)
    J = np.asarray(jax.jacfwd(f)(y, args), dtype=float)
    return {"max_abs_rate": float(np.max(np.abs(np.asarray(f(y, args))))), "min_state": float(np.min(np.asarray(y))),
            "max_real_eigenvalue": float(np.max(np.linalg.eigvals(J).real))}
