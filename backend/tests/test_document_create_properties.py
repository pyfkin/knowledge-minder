import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from app.schemas.documents import DocumentCreate

TEXT_FIELDS = ("title", "content", "source_url")
REQUIRED_FIELDS = ("title", "content")
UTF8_TEXT = st.text(st.characters(codec="utf-8", exclude_characters="\x00"))
NONBLANK_TEXT = st.builds(
    lambda prefix, visible, suffix: prefix + visible + suffix,
    UTF8_TEXT,
    st.characters(categories=("L", "M", "N", "P", "S")),
    UTF8_TEXT,
)
VALID_DOCUMENTS = st.fixed_dictionaries(
    {"title": NONBLANK_TEXT, "content": NONBLANK_TEXT},
    optional={"source_url": st.none() | UTF8_TEXT},
)
NON_STRING_JSON = st.one_of(
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.lists(UTF8_TEXT),
    st.dictionaries(UTF8_TEXT, st.integers()),
)
BLANK_TEXT = st.text(alphabet=" \t\r\n\v\f\u00a0\u2003\u2028\u3000")
FORBIDDEN_CHARACTERS = st.just("\x00") | st.integers(0xD800, 0xDFFF).map(chr)


@settings(max_examples=100, database=None)
@given(payload=VALID_DOCUMENTS)
@example(payload={"title": "x", "content": "y"})
@example(payload={"title": "x", "content": "y", "source_url": None})
@example(payload={"title": "x", "content": "y", "source_url": ""})
@example(
    payload={
        "title": "  Cafe\u0301\t",
        "content": 'Line\r\n"Quote" \\ \U0001f600',
        "source_url": "\t ",
    }
)
def test_document_create_preserves_text_through_json(
    payload: dict[str, str | None],
) -> None:
    expected = {"source_url": None, **payload}
    document = DocumentCreate.model_validate(payload)
    assert document.model_dump() == expected
    assert (
        DocumentCreate.model_validate_json(json.dumps(payload)).model_dump() == expected
    )

    encoded = document.model_dump_json()
    assert json.loads(encoded) == expected
    assert DocumentCreate.model_validate_json(encoded).model_dump() == expected


@st.composite
def invalid_documents(draw: st.DrawFn) -> tuple[dict[str, object], str]:
    payload: dict[str, object] = dict(draw(VALID_DOCUMENTS))
    violation = draw(
        st.sampled_from(("missing", "null", "wrong_type", "blank", "forbidden"))
    )
    fields = (
        TEXT_FIELDS if violation in ("wrong_type", "forbidden") else REQUIRED_FIELDS
    )
    field = draw(st.sampled_from(fields))
    match violation:
        case "missing":
            del payload[field]
        case "null":
            payload[field] = None
        case "wrong_type":
            payload[field] = draw(NON_STRING_JSON)
        case "blank":
            payload[field] = draw(BLANK_TEXT)
        case "forbidden":
            payload[field] = "x" + draw(FORBIDDEN_CHARACTERS) + draw(UTF8_TEXT)
    return payload, field


@settings(max_examples=100, database=None)
@given(case=invalid_documents())
def test_document_create_rejects_contract_violations(
    case: tuple[dict[str, object], str],
) -> None:
    payload, field = case
    with pytest.raises(ValidationError) as caught:
        DocumentCreate.model_validate(payload)

    assert [error["loc"] for error in caught.value.errors()] == [(field,)]
