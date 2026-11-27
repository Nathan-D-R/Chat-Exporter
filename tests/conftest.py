import pytest


@pytest.fixture(autouse=True)
def _no_ambient_archive(monkeypatch):
    """Tests never see a real archive or host name from the environment."""
    monkeypatch.delenv("CHAT_EXPORTER_ARCHIVE", raising=False)
    monkeypatch.delenv("CHAT_EXPORTER_HOST", raising=False)
