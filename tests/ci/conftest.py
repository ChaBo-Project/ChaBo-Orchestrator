import pytest


@pytest.fixture(autouse=True)
def _offline_llm_startup_checks(monkeypatch):
    """Keep build_llm_client's startup check off the network in CI tests."""
    from components.llm import startup_checks

    def offline(base_url, api_key):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(startup_checks, "_fetch_models", offline)
    monkeypatch.setattr(startup_checks, "_models_cache", {})
