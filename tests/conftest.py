import pytest


@pytest.fixture(autouse=True)
def _isolated_archive(monkeypatch, tmp_path_factory):
    """Tests never see a real archive, host name or data folder from the environment.

    The archive is off unless a test turns it on, and the per-user data folder
    points at an empty temporary one in case a test forgets."""
    monkeypatch.setenv("CHAT_EXPORTER_ARCHIVE", "off")
    monkeypatch.delenv("CHAT_EXPORTER_HOST", raising=False)
    monkeypatch.delenv("CHAT_EXPORTER_SYNC_COOLDOWN", raising=False)
    monkeypatch.delenv("CHAT_EXPORTER_SYNC_BUDGET", raising=False)
    # No test may read this machine's real chat stores, whatever it forgets to patch.
    home = tmp_path_factory.mktemp("home")
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.delenv("CODEX_HOME", raising=False)
