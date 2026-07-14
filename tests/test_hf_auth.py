from app.core.hf_auth import get_hf_token, hf_hub_token_kwargs
from app.core.config import settings


def test_get_hf_token_reads_settings_hf_token(monkeypatch):
    monkeypatch.setattr(settings, "hf_token", "settings-token")

    assert get_hf_token() == "settings-token"
    assert hf_hub_token_kwargs() == {"token": "settings-token"}


def test_get_hf_token_returns_none_when_unset(monkeypatch):
    monkeypatch.setattr(settings, "hf_token", None)

    assert get_hf_token() is None
    assert hf_hub_token_kwargs() == {}
