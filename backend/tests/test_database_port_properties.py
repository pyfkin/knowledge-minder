import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from app.core.config import DatabaseSettings

PORT_NUMBERS = st.integers(min_value=1, max_value=65535)
INVALID_PORTS = st.one_of(
    st.integers(max_value=0).map(str),
    st.integers(min_value=65536).map(str),
    st.builds(
        lambda value, suffix: f"{value}{suffix}",
        PORT_NUMBERS,
        st.sampled_from((".0", "e0", "_0", " ", "x", "\t")),
    ),
    st.builds(
        lambda prefix, value: f"{prefix}{value}",
        st.sampled_from(("+", " ", "\t")),
        PORT_NUMBERS,
    ),
    st.text(alphabet="０１２３４５６７８９١٢٣٤٥٦٧٨٩٠", min_size=1),
)


def settings_for_port(value: str) -> DatabaseSettings:
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("POSTGRES_DB", "test_db")
        environment.setenv("POSTGRES_USER", "test_user")
        environment.setenv("POSTGRES_PASSWORD", "test-password")
        environment.setenv("POSTGRES_PORT", value)
        return DatabaseSettings(_env_file=None)


@settings(max_examples=100, database=None)
@given(number=PORT_NUMBERS, padding=st.integers(min_value=0, max_value=32))
@example(number=1, padding=0)
@example(number=65535, padding=0)
@example(number=1, padding=1)
@example(number=65535, padding=1)
def test_database_settings_parses_decimal_port(number: int, padding: int) -> None:
    assert settings_for_port("0" * padding + str(number)).port == number


@settings(max_examples=100, database=None)
@given(value=INVALID_PORTS)
@example(value="0")
@example(value="65536")
@example(value="00000")
@example(value="065536")
def test_database_settings_rejects_invalid_port(value: str) -> None:
    with pytest.raises(ValidationError) as caught:
        settings_for_port(value)

    assert [error["loc"] for error in caught.value.errors()] == [("port",)]
