"""The phoskintime command line: prep, networkmodel, clean (protwise and `all` removed in v0.7.0; KinOpt and TFOpt
are external tools and have no commands here)."""
from __future__ import annotations

import typer.main

import config.cli as cli


def test_cli_commands_are_prep_networkmodel_clean():
    assert set(typer.main.get_command(cli.app).commands) == {"prep", "networkmodel", "clean"}
