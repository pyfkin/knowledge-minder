from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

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
