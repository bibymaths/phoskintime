from __future__ import annotations

import json

from dashboard.registry import get_workflow, infer_workflow, launchable_workflows, registered_workflows
from dashboard.result_parser import discover_result_directory


def test_infer_workflow_from_metadata(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "metadata.json").write_text(json.dumps({"workflow": "tfopt.local"}), encoding="utf-8")

    descriptor = infer_workflow(discover_result_directory(root))

    assert descriptor.key in {"tfopt.local", "tfopt-local"}
    assert descriptor.label == "TFOpt local"


def test_infer_workflow_from_legacy_networkmodel_tables(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    (root / "scalar_objective.csv").write_text("x\n", encoding="utf-8")

    descriptor = infer_workflow(discover_result_directory(root))

    assert descriptor.key == "networkmodel.runner"


def test_registered_workflows_contains_result_and_launcher_entries():
    keys = {descriptor.key for descriptor in registered_workflows()}

    assert {"kinopt.local", "tfopt.local", "networkmodel.runner", "unknown"} <= keys
    assert {"prep", "networkmodel"} <= keys
    assert not {"protwise.runner", "protwise-model", "phoskintime-all"} & keys  # removed in v0.7.0
    assert not {"kinopt-local", "tfopt-local"} & keys  # KinOpt/TFOpt are external tools


def test_launchable_registry_entries_include_command_metadata():
    workflows = {workflow.key: workflow for workflow in launchable_workflows()}

    network = workflows["networkmodel"]
    assert network.pixi_task == "networkmodel"
    assert network.python_module == "networkmodel.runner"
    assert network.output_dir_arg == "--output-dir"
    assert network.accepted_arguments


def _spec(workflow_key: str, role: str):
    workflow = get_workflow(workflow_key)
    return next(spec for spec in workflow.input_assignments if spec.role == role)


def test_networkmodel_input_specs_match_csv_backend_readers():
    roles = ("kinase_network", "tf_network", "protein_file", "rna_file")  # A1: no separate phospho input

    for role in roles:
        spec = _spec("networkmodel", role)
        assert spec.extensions == (".csv",)
        assert "CSV" in spec.label


def test_config_input_specs_match_toml_only_runners():
    for workflow_key, roles in {
        "networkmodel": ("config",),
    }.items():
        for role in roles:
            spec = _spec(workflow_key, role)
            assert spec.extensions == (".toml",)
            assert "TOML" in spec.label
