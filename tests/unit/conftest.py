from collections.abc import Generator

import pytest

from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_unit_settings_env(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
