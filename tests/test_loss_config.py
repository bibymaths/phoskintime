"""N3: weighted MSE is the only loss. The former key ``loss`` was removed in v0.7.0 (owner decision 2026-12-02): an
old config that still sets it loads, and the key is ignored."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_config_has_no_loss_key():
    import tomllib

    assert "loss" not in tomllib.loads((ROOT / "configs" / "config.toml").read_text())["networkmodel"]


def test_an_old_loss_key_is_ignored(tmp_path):
    from phoskintime.config_loader import load_config_toml

    src = (ROOT / "configs" / "config.toml").read_text()
    p = tmp_path / "c.toml"
    p.write_text(src.replace("[networkmodel]\n", "[networkmodel]\nloss = 2\n", 1))
    cfg = load_config_toml(p)
    assert not hasattr(cfg, "loss_mode")


def test_loss_function_module_is_gone():
    assert not (ROOT / "phoskintime" / "networkmodel" / "LossFunction.py").exists()
