import pytest

from app.domain.documents import require_nonblank, require_valid_text


def test_require_nonblank_preserves_unicode_and_whitespace() -> None:
    text = " \tЗаметка 📚\n"

    assert require_nonblank(text) == text


@pytest.mark.parametrize("text", ["", " \t\n\u2003"])
def test_require_nonblank_rejects_blank_text(text: str) -> None:
    with pytest.raises(ValueError) as error:
        require_nonblank(text)

    assert str(error.value) == "must contain a non-whitespace character"


@pytest.mark.parametrize("text", [None, "", " \t\n", " \tЗаметка 📚\n"])
def test_require_valid_text_preserves_accepted_values(text: str | None) -> None:
    assert require_valid_text(text) == text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a\x00b", "must not contain U+0000"),
        ("a\ud800b", "must be encodable as UTF-8"),
        ("\ud800\x00", "must not contain U+0000"),
    ],
)
def test_require_valid_text_rejects_invalid_values(text: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        require_valid_text(text)

    assert str(error.value) == message
