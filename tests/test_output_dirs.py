"""X11: workflow output (logs) follows the run's output directory.

No hard-coded shared folder may be created or written when a run redirects its logs and passes
its own output directory.
"""
import logging

import pytest

def test_file_log_directory_is_created_lazily(tmp_path):
    from phoskintime.config.logconf import setup_logger

    log_dir = tmp_path / "default_logs"
    logger = setup_logger(name="x11_lazy_test", log_dir=str(log_dir))
    assert not log_dir.exists(), "setting up a logger must not create its log directory"
    logger.info("first message")
    for h in logger.handlers:
        h.flush()
    assert log_dir.is_dir()
    assert any(log_dir.iterdir())


def test_redirect_file_logs_moves_existing_and_future_loggers(tmp_path):
    from phoskintime.config.logconf import redirect_file_logs, setup_logger

    default_dir = tmp_path / "shared_default"
    run_dir = tmp_path / "run1" / "logs"
    before = setup_logger(name="x11_before_redirect", log_dir=str(default_dir))
    redirect_file_logs(run_dir, [default_dir])
    after = setup_logger(name="x11_after_redirect", log_dir=str(default_dir))
    explicit = setup_logger(name="x11_explicit_dir", log_dir=str(tmp_path / "explicit"))
    for lg in (before, after, explicit):
        lg.info("hello")
        for h in lg.handlers:
            h.flush()

    assert not default_dir.exists()
    names = sorted(p.name for p in run_dir.iterdir())
    assert any(n.startswith("x11_before_redirect_") for n in names)
    assert any(n.startswith("x11_after_redirect_") for n in names)
    assert any((tmp_path / "explicit").iterdir()), "an unrelated log_dir is not redirected"
    file_handlers = [h for h in before.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1


def test_importing_constants_creates_no_output_folders(tmp_path):
    import subprocess
    import sys

    code = ("import os, phoskintime.config.constants as c; "
            "print(os.path.isdir(c.OUT_DIR), os.path.isdir(c.LOG_DIR))")
    env = {**__import__("os").environ, "PHOSKINTIME_RESULTS_PROBE": "1"}
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    import phoskintime.config.constants as c
    existed = (c.OUT_DIR.is_dir(), c.LOG_DIR.is_dir())
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == [str(existed[0]), str(existed[1])], "import must not create OUT_DIR/LOG_DIR"
