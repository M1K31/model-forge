import pytest


@pytest.fixture(autouse=True)
def no_installed_heretic(monkeypatch):
    """Tests must never start a Heretic that happens to be installed."""
    monkeypatch.delenv("HERETIC_DIR", raising=False)
    monkeypatch.setattr("model_forge.heretic.find_command", lambda _dir: None)
