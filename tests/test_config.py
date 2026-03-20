import pytest
from pathlib import Path


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "my-test-key")
    # Re-import to pick up env
    import importlib
    import xai_imagine.config as cfg_module
    importlib.reload(cfg_module)
    assert cfg_module.settings.xai_api_key == "my-test-key"
    assert cfg_module.settings.max_concurrent_requests == 5


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "key")
    import importlib
    import xai_imagine.config as cfg_module
    importlib.reload(cfg_module)
    s = cfg_module.settings
    assert s.default_model_image == "grok-imagine-image"
    assert s.default_resolution == "1k"
    assert s.default_aspect_ratio == "1:1"
    assert s.output_dir == Path("output")
