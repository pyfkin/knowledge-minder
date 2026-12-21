import re
from ipaddress import ip_address
from logging import WARNING, getLogger
from pathlib import Path
from typing import Annotated
from unicodedata import category
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AnyHttpUrl, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from app.domain.grounded_answers import UUID_PATTERN, AnswerConfigurationInvalid

DEFAULT_POSTGRES_PORT = 5432


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="POSTGRES_",
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    db: str = Field(repr=False)
    user: str = Field(repr=False)
    password: SecretStr = Field(min_length=1)
    port: int = Field(default=DEFAULT_POSTGRES_PORT, strict=True, ge=1, le=65535)

    @field_validator("db", "user")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("port", mode="before")
    @classmethod
    def parse_port(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        if not value:
            return DEFAULT_POSTGRES_PORT
        if not value.isascii() or not value.isdecimal():
            raise ValueError("must be a decimal integer")
        return int(value)


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    base_url: str = Field(default="http://127.0.0.1:11434/v1", repr=False)
    api_key: SecretStr | None = None
    model: str = Field(
        default="qwen3:4b-instruct",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$",
    )
    timeout_seconds: int = Field(default=180, ge=1, le=300, strict=True)
    max_request_bytes: int = Field(default=3584, ge=2048, le=4096, strict=True)

    @field_validator("timeout_seconds", "max_request_bytes", mode="before")
    @classmethod
    def parse_integer(cls, value: object) -> object:
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            return int(value)
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        try:
            if any(char.isspace() or category(char) == "Cc" for char in value) or any(
                char in value for char in "\\?#"
            ):
                raise ValueError
            if re.search(r"%(?![0-9a-fA-F]{2})", value):
                raise ValueError
            url = urlsplit(value)
            host = url.hostname
            port = url.port
            if (
                not host
                or url.username is not None
                or url.netloc.endswith(":")
                or port == 0
                or (
                    url.scheme != "https"
                    and not (url.scheme == "http" and ip_address(host).is_loopback)
                )
            ):
                raise ValueError
            validated = AnyHttpUrl(value)
            if not validated.host:
                raise ValueError
            normalized_host = validated.host.removesuffix(".")
            if not normalized_host.startswith("[") and (
                len(normalized_host) > 253
                or any(
                    not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                    for label in normalized_host.split(".")
                )
            ):
                raise ValueError
        except ValueError:
            raise ValueError("invalid provider base URL") from None
        return str(validated).rstrip("/")

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value():
            return None
        if any(
            char.isspace() or category(char) == "Cc"
            for char in value.get_secret_value()
        ):
            raise ValueError("invalid provider API key")
        return value


def load_llm_settings() -> LLMSettings:
    """Resolve provider settings at the AI composition boundary."""
    settings_logger = getLogger("pydantic_settings")
    if settings_logger.getEffectiveLevel() < WARNING:
        settings_logger.setLevel(WARNING)
    try:
        return LLMSettings()
    except ValidationError, SettingsError, OSError, UnicodeError:
        raise AnswerConfigurationInvalid("invalid_llm_settings") from None


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=LLMSettings.model_config["env_file"],
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )
    base_url: str = Field(default="http://127.0.0.1:11434", repr=False)

    @field_validator("base_url")
    @classmethod
    def validate_origin(cls, value: str) -> str:
        try:
            if not re.fullmatch(
                r"http://(?:[0-9.]+|\[[0-9a-fA-F:.]+\])(?::[0-9]{1,5})?/?", value
            ):
                raise ValueError
            url = urlsplit(value)
            if (
                not url.hostname
                or not ip_address(url.hostname).is_loopback
                or url.port == 0
            ):
                raise ValueError
        except ValueError:
            raise ValueError("invalid embedding origin") from None
        return value.rstrip("/")


def load_embedding_settings() -> EmbeddingSettings:
    """Resolve provider settings at the AI composition boundary."""
    settings_logger = getLogger("pydantic_settings")
    if settings_logger.getEffectiveLevel() < WARNING:
        settings_logger.setLevel(WARNING)
    try:
        return EmbeddingSettings()
    except ValidationError, SettingsError, OSError, UnicodeError:
        raise AnswerConfigurationInvalid("invalid_embedding_settings") from None


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", hide_input_in_errors=True, strict=True
    )

    allowed_document_ids: list[Annotated[str, Field(pattern=UUID_PATTERN)]] = Field(
        min_length=1
    )


def load_rag_document_scope() -> frozenset[UUID]:
    try:
        return frozenset(UUID(value) for value in RagSettings().allowed_document_ids)
    except ValidationError, SettingsError, ValueError:
        raise AnswerConfigurationInvalid("invalid_rag_scope") from None
