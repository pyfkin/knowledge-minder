import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from ipaddress import ip_address
from logging import WARNING, getLogger
from pathlib import Path
from types import MappingProxyType
from typing import Annotated
from unicodedata import category
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AnyHttpUrl, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from app.domain.agent import JsonObject
from app.domain.grounded_answers import UUID_PATTERN, AnswerConfigurationInvalid
from app.domain.retrieval import SERVICE_NAME_PATTERN

DEFAULT_POSTGRES_PORT = 5432


class TraceSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRACE_", hide_input_in_errors=True, frozen=True
    )

    tenant_id: str = Field(default="local", pattern=r"^[A-Za-z0-9._-]{1,64}$")
    content_enabled: bool = False
    local_no_billing: bool = False


def load_trace_settings() -> TraceSettings:
    getLogger("pydantic_settings").setLevel(WARNING)
    try:
        return TraceSettings()
    except ValidationError, SettingsError, OSError, UnicodeError:
        raise AnswerConfigurationInvalid("invalid_trace_settings") from None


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
    attempt_timeout_seconds: int = Field(default=75, ge=1, le=300, strict=True)
    fallback_enabled: bool = False
    model_revision: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$"
    )
    max_request_bytes: int = Field(default=3584, ge=2048, le=4096, strict=True)

    @field_validator(
        "timeout_seconds", "attempt_timeout_seconds", "max_request_bytes", mode="before"
    )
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


class BudgetSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BUDGET_", hide_input_in_errors=True, frozen=True
    )

    max_input_tokens: int = Field(default=0, ge=0, le=2**63 - 1)
    rolling_input_tokens: int = Field(default=0, ge=0, le=2**63 - 1)
    rolling_output_tokens: int = Field(default=0, ge=0, le=2**63 - 1)
    max_request_cost_nanousd: int = Field(default=0, ge=0, le=2**63 - 1)
    rolling_cost_nanousd: int = Field(default=0, ge=0, le=2**63 - 1)


def load_budget_settings() -> BudgetSettings:
    try:
        return BudgetSettings()
    except ValidationError, SettingsError, OSError, UnicodeError:
        raise AnswerConfigurationInvalid("invalid_budget_settings") from None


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


McpDocumentId = Annotated[str, Field(pattern=UUID_PATTERN)]


class McpClientSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MCP_", hide_input_in_errors=True, frozen=True
    )

    bearer_token: SecretStr
    port: int = Field(default=8001, ge=1, le=65535)

    @field_validator("bearer_token")
    @classmethod
    def validate_bearer_token(cls, value: SecretStr) -> SecretStr:
        if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value.get_secret_value()):
            raise ValueError("invalid bearer token")
        return value


class McpSettings(McpClientSettings):
    service_name: str = Field(pattern=SERVICE_NAME_PATTERN)
    allowed_origin: str | None = None
    incident_document_ids: tuple[McpDocumentId, ...] = Field(min_length=1, max_length=6)
    runbook_document_ids: tuple[McpDocumentId, ...]
    incident_runbook_map: str

    @field_validator("allowed_origin")
    @classmethod
    def validate_origin(cls, value: str | None) -> str | None:
        if value is not None:
            url = urlsplit(value)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.port == 0
                or not re.fullmatch(r"https?://[A-Za-z0-9.\[\]:-]+", value)
            ):
                raise ValueError("invalid origin")
        return value


@dataclass(frozen=True, slots=True)
class McpConfiguration:
    service_name: str
    bearer_token: SecretStr
    port: int
    allowed_origin: str | None
    incident_ids: tuple[UUID, ...]
    runbook_ids: frozenset[UUID]
    incident_runbooks: Mapping[UUID, UUID]


def validate_triage_provider(settings: LLMSettings) -> None:
    try:
        endpoint = urlsplit(settings.base_url)
        if (
            endpoint.hostname is None
            or not ip_address(endpoint.hostname).is_loopback
            or endpoint.path != "/v1"
        ):
            raise ValueError
    except ValueError:
        raise AnswerConfigurationInvalid("invalid_triage_provider_endpoint") from None


def load_incident_triage_settings() -> tuple[LLMSettings, McpClientSettings]:
    getLogger("pydantic_settings").setLevel(WARNING)
    try:
        llm = LLMSettings(_env_file=None)
        validate_triage_provider(llm)
        return llm, McpClientSettings()
    except ValidationError, SettingsError, OSError, ValueError:
        raise AnswerConfigurationInvalid("invalid_triage_configuration") from None


def load_mcp_configuration() -> McpConfiguration:
    try:
        settings = McpSettings()
        rag_scope = load_rag_document_scope()
        incidents = tuple(map(UUID, settings.incident_document_ids))
        runbooks = frozenset(map(UUID, settings.runbook_document_ids))
        if (
            len(set(incidents)) != len(incidents)
            or len(runbooks) != len(settings.runbook_document_ids)
            or not rag_scope.issuperset(incidents)
            or not runbooks <= rag_scope
        ):
            raise ValueError("invalid document scope")
        mappings: dict[UUID, UUID] = {}
        for key, value in json.loads(
            JsonObject(settings.incident_runbook_map).text
        ).items():
            if (
                not isinstance(value, str)
                or re.fullmatch(UUID_PATTERN, key) is None
                or re.fullmatch(UUID_PATTERN, value) is None
            ):
                raise ValueError("invalid mapping")
            incident, runbook = UUID(key), UUID(value)
            if (
                incident in mappings
                or incident not in incidents
                or runbook not in runbooks
            ):
                raise ValueError("invalid mapping scope")
            mappings[incident] = runbook
    except AnswerConfigurationInvalid, ValidationError, SettingsError, ValueError:
        raise AnswerConfigurationInvalid("invalid_mcp_configuration") from None
    return McpConfiguration(
        settings.service_name,
        settings.bearer_token,
        settings.port,
        settings.allowed_origin,
        incidents,
        runbooks,
        MappingProxyType(mappings),
    )
