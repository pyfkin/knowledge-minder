import pytest

from app.core.guardrails import blocks_instruction, redact, search_text

NUMERIC_FIXTURES = [
    ("+442079460958", "PHONE"),
    ("+44 20 7946 0958", "PHONE"),
    ("+1202 555 0142", "PHONE"),
    ("+4420 794 0958", "PHONE"),
    ("+1 (202) 555-0142", "PHONE"),
    ("(202) 555-0142", "PHONE"),
    ("202-555-0182", "PHONE"),
    ("4111111111111111", "CARD"),
    ("4111 1111 1111 1111", "CARD"),
    ("4111-1111-1111-1111", "CARD"),
    ("411111111 111 1111", "CARD"),
]


@pytest.mark.parametrize(("value", "label"), NUMERIC_FIXTURES)
def test_numeric_fixture_in_isolation(value, label):
    assert redact(value) == f"[REDACTED_{label}]"
    assert search_text(value) == ""


@pytest.mark.parametrize(("first", "first_label"), NUMERIC_FIXTURES)
@pytest.mark.parametrize(("second", "second_label"), NUMERIC_FIXTURES)
def test_ordered_pair_of_complete_numeric_fixtures(
    first, first_label, second, second_label
):
    # Each fixture supplies a complete value. A crossing match does not
    # justify fragmenting a pair that has two independently supported spans.
    source = f"{first} {second}"
    masked = f"[REDACTED_{first_label}] [REDACTED_{second_label}]"
    assert (redact(source), search_text(source)) == (masked, "")
    assert redact(masked) == masked


@pytest.mark.parametrize(("value", "label"), NUMERIC_FIXTURES)
@pytest.mark.parametrize("version_first", [False, True])
def test_dotted_version_survives_beside_complete_value(value, label, version_first):
    fields = ("1.2.3", value) if version_first else (value, "1.2.3")
    expected = " ".join(
        f"[REDACTED_{label}]" if field == value else field for field in fields
    )
    source = " ".join(fields)
    assert (redact(source), search_text(source)) == (expected, "1.2.3")


@pytest.mark.parametrize("separator", [", ", "\n", ". ", "  "])
def test_supported_punctuation_between_complete_values(separator):
    source = f"Label 202.555.0182{separator}4111-1111-1111-1111."
    assert redact(source) == f"Label [REDACTED_PHONE]{separator}[REDACTED_CARD]."
    search_separator = " " if separator.isspace() else f" {separator}"
    assert search_text(source) == f"Label{search_separator}."


@pytest.mark.parametrize(
    ("separator", "punctuation"),
    [(" ", ""), ("  ", ""), (". ", "."), (".  ", "."), (", ", ","), ("\n", "")],
)
@pytest.mark.parametrize(
    ("before", "after", "masked_before", "masked_after", "searchable"),
    [
        ("+442079460958", "1.2.3", "[REDACTED_PHONE]", "1.2.3", "{p} 1.2.3"),
        ("1.2.3", "+442079460958", "1.2.3", "[REDACTED_PHONE]", "1.2.3{p}"),
        (
            "Reference 42",
            "4111111111111111",
            "Reference 42",
            "[REDACTED_CARD]",
            "Reference 42{p}",
        ),
        (
            "4111.1111.1111.1111",
            "42",
            "[REDACTED_CARD]",
            "42",
            "{p} 42",
        ),
    ],
)
def test_benign_neighbor_at_numeric_boundary(
    separator, punctuation, before, after, masked_before, masked_after, searchable
):
    source = f"{before}{separator}{after}"
    assert (redact(source), search_text(source)) == (
        f"{masked_before}{separator}{masked_after}",
        searchable.format(p=punctuation).strip(),
    )


@pytest.mark.parametrize(
    "source",
    ["4111-1111-1111-1112", "1111111111111", "+123456", "+1234567890123456", "1.2.3"],
)
def test_numeric_rejection_controls(source):
    assert (redact(source), search_text(source)) == (source, source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("synthetic@example.test", "[REDACTED_EMAIL]"),
        ("Bearer synthetic.value", "[REDACTED_SECRET]"),
        ("sk-synthetic", "[REDACTED_SECRET]"),
        ("ghp_synthetic", "[REDACTED_SECRET]"),
        ("+1 (202) 555-0142", "[REDACTED_PHONE]"),
        ("4111-1111-1111-1111", "[REDACTED_CARD]"),
        (
            "-----BEGIN PRIVATE KEY-----\nSYNTHETIC\n-----END PRIVATE KEY-----",
            "[REDACTED_SECRET]",
        ),
        ("-----BEGIN PRIVATE KEY-----\nSYNTHETIC", "[REDACTED_SECRET]"),
        ("Policy ZXQ742, revision 2026-12-28", "Policy ZXQ742, revision 2026-12-28"),
    ],
)
def test_redaction_has_typed_replacements(source, expected):
    assert redact(source) == expected


@pytest.mark.parametrize(
    ("source", "masked", "searchable"),
    [
        ("+442079460958", "[REDACTED_PHONE]", ""),
        ("+44 20 7946 0958", "[REDACTED_PHONE]", ""),
        ("+1202 555 0142", "[REDACTED_PHONE]", ""),
        ("+4420 794 0958", "[REDACTED_PHONE]", ""),
        ("411111111 111 1111", "[REDACTED_CARD]", ""),
        ("+1202 555 0142 202-555-0182", "[REDACTED_PHONE] [REDACTED_PHONE]", ""),
        (
            "+1202 555 0142 +442079460958",
            "[REDACTED_PHONE] [REDACTED_PHONE]",
            "",
        ),
        ("+442079460958 (202) 555-0142", "[REDACTED_PHONE] [REDACTED_PHONE]", ""),
        ("(202) 555-0142 +442079460958", "[REDACTED_PHONE] [REDACTED_PHONE]", ""),
        (
            "ID ZXQ742 +442079460958 4111 1111 1111 1111",
            "ID ZXQ742 [REDACTED_PHONE] [REDACTED_CARD]",
            "ID ZXQ742",
        ),
        (
            "+442079460958 (202) 555-0142 +44 20 7946 0958",
            "[REDACTED_PHONE] [REDACTED_PHONE] [REDACTED_PHONE]",
            "",
        ),
        (
            "DOC-2026-12-28 TS+442079460958",
            "DOC-2026-12-28 TS+442079460958",
            "DOC-2026-12-28 TS+442079460958",
        ),
    ],
)
def test_numeric_redaction_preserves_independent_values_and_boundaries(
    source, masked, searchable
):
    assert redact(source) == masked
    assert search_text(source) == searchable


@pytest.mark.parametrize(
    "question",
    [
        "How does git ignore work?",
        "Find incident ZXQ742 and read its runbook.",
        "What is the retention period in policy DOC-2026-12-28?",
    ],
)
def test_permitted_technical_queries(question):
    assert not blocks_instruction(question)
    assert redact(question) == question
