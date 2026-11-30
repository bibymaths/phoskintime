"""N6: posterior sampling is refused under the legacy data term (not a likelihood); LK-2 allows it with
observation_model = log_fc_gaussian."""
from types import SimpleNamespace

import pytest


def test_default_is_off_and_passes():
    from networkmodel.runner import check_posterior_disabled

    check_posterior_disabled(SimpleNamespace(posterior_sampling=False))


def test_request_is_refused_with_n6_message():
    from networkmodel.runner import check_posterior_disabled

    with pytest.raises(ValueError, match="N6"):
        check_posterior_disabled(SimpleNamespace(posterior_sampling=True))


def test_allowed_with_the_lk1_likelihood():
    from networkmodel.runner import check_posterior_disabled

    check_posterior_disabled(SimpleNamespace(posterior_sampling=True, observation_model="log_fc_gaussian"))
