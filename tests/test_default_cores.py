"""Owner decision 2026-12-03: profiles and similar parallel work use the machine's cores by default."""
from sbmlsim.fit.runner import resolve_n_cores


def test_profiles_default_to_the_machines_cores():
    import inspect

    from networkmodel.profiles_sbmlsim import profile_cores, run_profiles

    assert inspect.signature(run_profiles).parameters["cores"].default is None
    assert profile_cores(None) == resolve_n_cores(None)  # all available cores but one
    assert profile_cores(0) == resolve_n_cores(None)
    assert profile_cores(1) == 1


def test_the_apps_default_cores_follow_the_machine():
    from networkmodel.app.backend import settings_schema

    cores = next(o for o in settings_schema() if o["key"] == "cores")
    assert cores["default"] == resolve_n_cores(None)
