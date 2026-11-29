"""DECISIONS_S3 item 1: fit_inside_interval is exact, from the fit's own data term, not from the profiles.

fit_inside_interval = (data term at theta-hat_fit - data-only reference f_ref) <= threshold. A profile is a minimum
over the other parameters, so this bounds every parameter's profile at its fitted value at once (KNOWN_ISSUES N30:
computed profiles can miss the valley the fit found). The profile interval columns stay as information only.
"""
import pandas as pd
import pytest

from tests.test_parameter_status import _case

pytestmark = pytest.mark.xfail(strict=True, reason="DECISIONS_S3 1: exact fit_inside rule not implemented yet")

NOTE = "fitted value set by the prior"


def _status(fit_gap, prof=None, ident=None):
    from networkmodel.utils import parameter_status

    d, names, slices, th, xl, xu = _case()
    return parameter_status(names, th, xl, xu, slices, d, fixed_names=["c_k[K3]"], identifiability=ident,
                            profile_info=prof, fit_gap=fit_gap).set_index("parameter")


def test_within_threshold_every_fit_is_inside_even_if_the_computed_profile_says_otherwise():
    # B7 (N30): data(theta_fit) - f_ref = 1.146e-3 < threshold 1.360e-3, but the profile interval excludes the fit
    prof = {"tf_scale": {"value_data_only": 3.0, "lower": 2.5, "upper": 4.0}}  # fit 1.0 is outside [2.5, 4]
    ident = {"tf_scale": "estimate (two-sided)"}
    st = _status({"data_fit": 0.0344148, "f_ref": 0.0332692, "threshold": 1.360e-3}, prof, ident)
    free = [p for p in st.index if p != "c_k[K3]"]
    assert all(st.loc[p, "fit_inside_interval"] == True for p in free)  # noqa: E712
    assert NOTE not in st.loc["tf_scale", "label"] and st.loc["tf_scale", "is_estimate"]
    assert st.loc["tf_scale", "profile_lower"] == 2.5  # the profile interval is still reported


def test_beyond_threshold_no_fit_is_shown_inside():
    st = _status({"data_fit": 0.0348450, "f_ref": 0.0332693, "threshold": 1.360e-3},
                 ident={"tf_scale": "estimate (two-sided)"})
    free = [p for p in st.index if p != "c_k[K3]"]
    assert all(st.loc[p, "fit_inside_interval"] == False for p in free)  # noqa: E712
    assert NOTE in st.loc["tf_scale", "label"] and NOTE in st.loc["tf_scale", "status"]
    assert not st.loc["tf_scale", "is_estimate"]


def test_equal_to_threshold_counts_as_inside():
    st = _status({"data_fit": 1.5, "f_ref": 1.0, "threshold": 0.5})
    assert st.loc["tf_scale", "fit_inside_interval"] == True  # noqa: E712


def test_without_a_reference_or_for_fixed_parameters_it_is_not_evaluated():
    prof = {"tf_scale": {"value_data_only": 3.0, "lower": 2.5, "upper": 4.0}}
    st = _status(None, prof)  # profiles alone no longer decide it
    assert st["fit_inside_interval"].isna().all() and not any(NOTE in x for x in st["label"])
    st = _status({"data_fit": 1.0, "f_ref": float("nan"), "threshold": 0.1})
    assert st["fit_inside_interval"].isna().all()
    st = _status({"data_fit": 1.0, "f_ref": 0.99, "threshold": 0.1})
    assert pd.isna(st.loc["c_k[K3]", "fit_inside_interval"])
