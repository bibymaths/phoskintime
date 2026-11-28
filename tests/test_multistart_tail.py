"""M3 review M2: prior hyperparameters on the tail of θ (c_k partial pooling) must not change the model-parameter
starts: the model block is drawn from the seed's stream exactly as without a tail; the tail from its own stream."""
import numpy as np
import pytest


@pytest.mark.xfail(strict=True, reason="M3 review M2")
def test_model_block_of_every_start_is_independent_of_the_tail():
    from networkmodel.BayesianInference import generate_multistart_initials

    rng = np.random.default_rng(0)
    n, k = 8, 2
    lo, hi = rng.uniform(-9, -2, n + k), rng.uniform(0, 3, n + k)
    th0 = (lo + hi) / 2
    a = generate_multistart_initials(th0[:n], lo[:n], hi[:n], 5, 42)
    b = generate_multistart_initials(th0, lo, hi, 5, 42, n_tail=k)
    for sa, sb in zip(a, b):
        np.testing.assert_array_equal(sa, sb[:n])
        assert np.all(sb[n:] >= lo[n:]) and np.all(sb[n:] <= hi[n:])
    assert len({tuple(s[n:]) for s in b[1:]}) == 4  # the tail is drawn too
