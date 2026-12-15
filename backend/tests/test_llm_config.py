import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import LLMSettings, load_llm_settings
from app.domain.grounded_answers import AnswerConfigurationInvalid


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/v1",
        "https://example.test/%xz",
        "https://example.test/%1",
        "https://bad..example.test/v1",
        "https://-bad.example.test/v1",
        "https://bad_.example.test/v1",
        "https://" + "a" * 64 + ".test/v1",
        "http://192.0.2.1/v1",
        "https:///v1",
        "https://example.test/v1?",
        "https://example.test/v1#",
        "https://user@example.test/v1",
        "https://example.test:/v1",
        "https://example.test:0/v1",
        "https://example.test\\v1",
    ],
)
def test_rejects_malformed_or_unapproved_url(url: str) -> None:
    with pytest.raises(ValidationError, match="invalid provider base URL") as failure:
        LLMSettings(_env_file=None, base_url=url)
    assert url not in str(failure.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model", "_model"),
        ("model", "é"),
        ("model", "x" * 129),
        ("timeout_seconds", 0),
        ("timeout_seconds", 301),
        ("timeout_seconds", True),
        ("max_request_bytes", 2047),
        ("max_request_bytes", 4097),
        ("api_key", SecretStr("synthetic\tkey")),
        ("api_key", SecretStr("synthetic\x00key")),
    ],
)
def test_invalid_settings_are_safe(name: str, value: object) -> None:
    fields: dict[str, Any] = {name: value}
    with pytest.raises(ValidationError) as failure:
        LLMSettings(_env_file=None, **fields)
    assert "synthetic" not in str(failure.value)


def test_default_and_explicit_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LLMSettings.model_fields:
        monkeypatch.delenv(f"LLM_{name.upper()}", raising=False)
    settings = LLMSettings(_env_file=None)
    assert settings.base_url == "http://127.0.0.1:11434/v1"
    assert (settings.model, settings.timeout_seconds, settings.max_request_bytes) == (
        "qwen3:4b-instruct",
        180,
        3584,
    )
    assert settings.api_key is None
    explicit = LLMSettings(
        _env_file=None, base_url="http://[::1]:11434/v1///", api_key=SecretStr("")
    )
    assert explicit.base_url == "http://[::1]:11434/v1"
    assert explicit.api_key is None
    assert LLMSettings(
        _env_file=None, base_url="https://example.test/v1/"
    ).base_url == ("https://example.test/v1")


def test_default_dotenv_path_in_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    dotenv = LLMSettings.model_config["env_file"]
    assert isinstance(dotenv, Path)
    workspace = Path(os.environ.get("TMPDIR", ".")).resolve()
    if not workspace.name.startswith("km-verify-") or dotenv.parent != workspace:
        pytest.skip(
            "default dotenv experiment requires the isolated verification runner"
        )
    for name in LLMSettings.model_fields:
        monkeypatch.delenv(f"LLM_{name.upper()}", raising=False)
    monkeypatch.chdir(tmp_path)
    assert LLMSettings().model == "qwen3:4b-instruct"
    with dotenv.open("x", encoding="utf-8") as file:
        file.write(
            "LLM_MODEL=synthetic-model\nLLM_API_KEY=synthetic-marker\n"
            "LLM_TIMEOUT_SECONDS=45\nPOSTGRES_DB=ignored\nUNRELATED=ignored\n"
        )
    try:
        caplog.set_level("DEBUG")
        settings = load_llm_settings()
        assert settings.model == "synthetic-model"
        assert settings.timeout_seconds == 45
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == "synthetic-marker"
        assert "synthetic-marker" not in repr(settings)
        assert "synthetic-marker" not in caplog.text
        monkeypatch.setenv("PYDANTIC_SETTINGS_DEBUG", "1")
        caplog.set_level("DEBUG", logger="pydantic_settings")
        assert load_llm_settings().api_key == settings.api_key
        assert "synthetic-marker" not in caplog.text
        monkeypatch.setenv("LLM_MODEL", "environment-model")
        assert LLMSettings().model == "environment-model"
        marker = "synthetic forbidden key"
        monkeypatch.setenv("LLM_API_KEY", marker)
        with pytest.raises(AnswerConfigurationInvalid) as failure:
            load_llm_settings()
        assert marker not in str(failure.value)
        assert marker not in caplog.text
    finally:
        dotenv.unlink()
