"""The settings the runner fits with (PosteriorObjective.live_settings) carry every setting the problem builder reads.

The rebuild (networkmodel.problem.load_problem) builds the problem from the run's recorded effective settings; the fit
builds it from live_settings(args). A setting the builder reads that live_settings does not carry is recorded but
not applied to the fit (found for observable_scaling: the fit optimised the fold-change objective while the run
recorded and rebuilt the analytic scaling, and the rebuild check failed).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _keys_read(path: Path) -> set[str]:
    """Top-level settings keys read in a module (``settings.get("k"``, ``settings["k"]``, ``eff.get``/``eff[``)."""
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r'\b(?:settings|eff)(?:\.get\(|\[)"([a-z_]+)"', text))


def test_live_settings_carry_every_setting_the_builder_reads(monkeypatch):
    import networkmodel.runner as runner
    from networkmodel.PosteriorObjective import live_settings

    args, _ = runner.parse_runtime_args([])
    live = live_settings(args)
    options = live.get("options", {})
    read = _keys_read(ROOT / "networkmodel" / "problem.py") | _keys_read(ROOT / "networkmodel" / "PosteriorObjective.py")
    # optimizer_criteria: copied from the recorded settings into model_spec (write_model_spec), not read to build the
    # problem; it belongs to the JAX optimizer (PHASE_FINAL_ADD6 D: removed).
    missing = sorted(k for k in read - {"optimizer_criteria"} if k not in live and k not in options)
    assert missing == [], f"read by the problem builder but not carried by live_settings: {missing}"


def test_observable_scaling_reaches_the_fit():
    import networkmodel.runner as runner
    from networkmodel.PosteriorObjective import live_settings

    args, _ = runner.parse_runtime_args(["--observable-scaling", "analytic_scale"])
    assert live_settings(args)["observable_scaling"] == "analytic_scale"
