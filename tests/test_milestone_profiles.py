"""phoskintime/networkmodel/analysis/milestone_profiles.py: label counting (a greedy regex once dropped "(two-sided)" and "(flat)")."""
import pytest

from phoskintime.networkmodel.analysis.milestone_profiles import base_label


@pytest.mark.parametrize("label, base", [
    ("estimate (two-sided)", "estimate (two-sided)"),
    ("estimate (two-sided) (approximate: near-converged)", "estimate (two-sided)"),
    ("not identifiable (flat) (approximate: near-converged)", "not identifiable (flat)"),
    ("upper limit only (lower side not assessed) (approximate: near-converged)", "upper limit only"),
    ("lower limit only (upper side not assessed)", "lower limit only"),
    ("not assessed", "not assessed"),
])
def test_base_label(label, base):
    assert base_label(label) == base
