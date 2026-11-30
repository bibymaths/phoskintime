"""PERF-1: the persistent JAX compilation cache and the optimizer without host callbacks (issue X13)."""
import numpy as np
import pytest


# --- PERF-1: persistent compilation cache configuration -------------------------------------

def test_cache_dir_resolution(monkeypatch, tmp_path):
    from common import jax_cache

    monkeypatch.delenv(jax_cache.JAX_CACHE_ENV, raising=False)
    assert jax_cache.resolve_cache_dir() == jax_cache.DEFAULT_JAX_CACHE_DIR
    for off in ("off", "0", "false", "none", ""):
        monkeypatch.setenv(jax_cache.JAX_CACHE_ENV, off)
        assert jax_cache.resolve_cache_dir() is None
    monkeypatch.setenv(jax_cache.JAX_CACHE_ENV, str(tmp_path / "c"))
    assert jax_cache.resolve_cache_dir() == tmp_path / "c"


def test_configure_cache_sets_jax_config(tmp_path):
    import jax
    from common import jax_cache

    old_dir = jax.config.jax_compilation_cache_dir
    old_min = jax.config.jax_persistent_cache_min_compile_time_secs
    try:
        assert jax_cache.configure_persistent_compilation_cache("off") is None
        used = jax_cache.configure_persistent_compilation_cache(tmp_path / "jc")
        assert used == tmp_path / "jc" and used.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(tmp_path / "jc")
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
    finally:
        jax.config.update("jax_compilation_cache_dir", old_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", old_min)


def test_optimizer_has_no_host_callback_by_default(monkeypatch):
    """PERF-1c: jaxopt printing (a host callback) is off unless asked for."""
    import jaxopt
    import numpy as np
    import jax.numpy as jnp
    from networkmodel.backend import optimize_scalar_objective

    seen = []
    real = jaxopt.ProjectedGradient

    def spy(*a, **k):
        seen.append(k.get("verbose"))
        return real(*a, **k)

    monkeypatch.setattr(jaxopt, "ProjectedGradient", spy)
    optimize_scalar_objective(lambda x: jnp.sum((x - 0.3) ** 2), np.ones(2) * 0.5, np.zeros(2), np.ones(2), maxiter=2)
    optimize_scalar_objective(lambda x: jnp.sum((x - 0.3) ** 2), np.ones(2) * 0.5, np.zeros(2), np.ones(2), maxiter=2,
                              verbose=1)
    assert seen == [0, 1]
