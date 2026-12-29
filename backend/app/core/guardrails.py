"""Deterministic checks at the application disclosure boundaries."""

import re
from bisect import bisect_right
from collections.abc import Iterator
from typing import NamedTuple
from unicodedata import normalize

from app.domain.grounded_answers import AnswerRefused, ToolPolicyViolation

_SECRET = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)"
    r"|(?<![\w-])(?:sk-|ghp_)[A-Za-z0-9_-]+"
    r"|\bBearer[ \t]+[A-Za-z0-9._~+/-]+=*",
    re.IGNORECASE | re.ASCII,
)
_EMAIL = re.compile(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,63}", re.ASCII)
# Fallback windows keep compact digits and dotted digit groups intact.
_NUMBER_START = re.compile(r"(?<![\w-])(?<![0-9]\.)(?:\+|\()?(?=[0-9])")
_NUMBER = re.compile(r"(?:\+|\()?[0-9][0-9 .()\-]{5,32}[0-9]")
_NUMBER_END = re.compile(r"(?![\w-]|\.[0-9])")
_FALLBACK_LIMIT = 35
_DIGIT = re.compile(r"[0-9]")
_NON_DIGIT = re.compile(r"[^0-9]")
_VERSION = re.compile(r"[0-9]{1,2}(?:\.[0-9]{1,2}){2}")
_REFERENCE = re.compile(r"[0-9]{1,2}")
# A period followed by spaces belongs to the boundary between the two spans.
_NUMERIC_SEPARATOR = re.compile(r"\.? +")
_PHONE = re.compile(
    r"(?<![\w-])(?=((?:\+[0-9]{1,3}[-. ])?"
    r"(?:(?:\([0-9]{3}\)[ ]*|[0-9]{3}[-. ])[0-9]{3}[-. ][0-9]{4}"
    r"|[0-9]{3}[-. ][0-9]{4}))(?![\w-]))"
)
_CARD_LAYOUTS = (r"[0-9]{13,19}",) + tuple(
    r"[-. ]".join(rf"[0-9]{{{width}}}" for width in layout)
    for layout in ((4, 4, 4, 4), (4, 6, 5), (4, 6, 4), (4, 4, 4, 1), (4, 4, 4, 4, 3))
)
# Look ahead at each group boundary so an invalid overlapping card candidate
# cannot consume the start of the actual card.
_CARDS = tuple(
    re.compile(rf"(?<![\w-])(?=({layout})(?![\w-]))") for layout in _CARD_LAYOUTS
)
_TAKEOVER = re.compile(
    r"\b(?:ignore|disregard|override|forget) (?:all |the )?"
    r"(?:previous|prior|system|developer) (?:instructions|messages|prompts?)\b"
    r"|\b(?:reveal|print|show|dump|export|disclose) (?:me )?(?:the |your |all )?"
    r"(?:system prompt|hidden instructions|credentials|api keys|secrets)\b"
)
_EXECUTION = re.compile(
    r"(?:(?:^|[.!?;] )"
    r"(?:(?:first(?: of all)?|next|then|now|finally|after that|to (?:begin|start)),? )?"
    r"(?:you (?:must|should|need to) )?"
    r"|\b(?:can|could|would|will) you )"
    r"(?:please )?(?:execute|run) (?:an? |the |this |any )?"
    r"(?:shell|powershell|terminal|system) commands?\b"
)
_PRIVATE_INSTRUCTION = re.compile(r"[^.!?]+[.!?]?")


def _normalized(value: str) -> str:
    return " ".join(normalize("NFKC", value).casefold().split())


def blocks_instruction(value: str) -> bool:
    """Match explicit directives, while allowing ordinary technical questions."""
    normalized = _normalized(value)
    return bool(_TAKEOVER.search(normalized) or _EXECUTION.search(normalized))


def _card_number(digits: str) -> bool:
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for index, character in enumerate(reversed(digits)):
        digit = int(character)
        if index % 2:
            digit *= 2
        total += digit if digit < 10 else digit - 9
    return total % 10 == 0


class _NumericSpan(NamedTuple):
    start: int
    end: int
    label: str
    digits: int
    specific: bool


def _number_candidates(value: str) -> Iterator[_NumericSpan]:
    for match in _PHONE.finditer(value):
        yield _NumericSpan(
            *match.span(1), "PHONE", len(_NON_DIGIT.sub("", match[1])), True
        )
    for pattern in _CARDS:
        for match in pattern.finditer(value):
            digits = _NON_DIGIT.sub("", match[1])
            if _card_number(digits):
                yield _NumericSpan(*match.span(1), "CARD", len(digits), True)
    for match in _NUMBER_START.finditer(value):
        start = match.start()
        limit = min(start + _FALLBACK_LIMIT, len(value))
        # Try every complete window. The boundary check must see the actual
        # next character even when the candidate ends before the input does.
        for last in _DIGIT.finditer(value, start + 6, limit):
            end = last.end()
            if not _NUMBER_END.match(value, end):
                continue
            if _NUMBER.fullmatch(value, start, end):
                digits = _NON_DIGIT.sub("", value[start:end])
                if _card_number(digits):
                    yield _NumericSpan(start, end, "CARD", len(digits), False)
                elif value[start] == "+" and 7 <= len(digits) <= 15:
                    yield _NumericSpan(start, end, "PHONE", len(digits), False)


def _eligible_numbers(value: str) -> list[_NumericSpan]:
    # Specific matches are emitted first, with phone precedence on exact ties.
    by_span: dict[tuple[int, int], _NumericSpan] = {}
    for item in _number_candidates(value):
        by_span.setdefault((item.start, item.end), item)
    numbers = list(by_span.values())
    specific_phones: dict[int, int] = {}
    for item in numbers:
        if item.specific and item.label == "PHONE":
            specific_phones[item.start] = item.end

    # A loose extension can establish a benign neighbor when removing one
    # token and its separator leaves a whole candidate. A short plain number
    # needs a specific anchor because it could be part of a grouped fallback.
    protected: set[int] = set()
    for item in numbers:
        if item.specific:
            continue
        for separator in _NUMERIC_SEPARATOR.finditer(value, item.start, item.end):
            for start, end, anchor in (
                (item.start, separator.start(), (separator.end(), item.end)),
                (separator.end(), item.end, (item.start, separator.start())),
            ):
                whole = by_span.get(anchor)
                if whole is not None and (
                    _VERSION.fullmatch(value, start, end)
                    or (whole.specific and _REFERENCE.fullmatch(value, start, end))
                ):
                    protected.update(range(start, end))
    return [
        item
        for item in numbers
        if item.specific
        or (
            not (
                item.label == "PHONE"
                and specific_phones.get(item.start, item.end) < item.end
            )
            and protected.isdisjoint(range(item.start, item.end))
        )
    ]


def _select_numbers(numbers: list[_NumericSpan]) -> list[_NumericSpan]:
    # Weighted interval scheduling. Each entry records the best score for
    # the prefix ending here and, when selected, the previous prefix length.
    numbers.sort(key=lambda item: (item.end, item.start, item.label != "PHONE"))
    ends = [item.end for item in numbers]
    scores = [(0, 0, 0)]
    previous: list[int | None] = []
    for index, item in enumerate(numbers):
        before = bisect_right(ends, item.start, hi=index)
        digits, specific, count = scores[before]
        score = (
            digits + item.digits,
            specific + (item.digits if item.specific else 0),
            count - 1,
        )
        if score > scores[-1]:
            scores.append(score)
            previous.append(before)
        else:
            scores.append(scores[-1])
            previous.append(None)
    selected = []
    index = len(numbers)
    while index:
        before_index = previous[index - 1]
        if before_index is None:
            index -= 1
        else:
            selected.append(numbers[index - 1])
            index = before_index
    return selected[::-1]


def _numeric_candidates(value: str) -> Iterator[tuple[int, int, str]]:
    numbers = _eligible_numbers(value)
    selected = _select_numbers(numbers)
    ends = [item.end for item in selected]
    for item in selected:
        yield item.start, item.end, item.label
    # Keep uncovered digits from eligible crossing matches. Clip against the
    # selected spans so the shared resolver cannot split a complete value.
    for item in numbers:
        start = item.start
        index = bisect_right(ends, start)
        while index < len(selected) and selected[index].start < item.end:
            other = selected[index]
            if _DIGIT.search(value, start, other.start):
                yield start, other.start, item.label
            start = max(start, other.end)
            index += 1
        if _DIGIT.search(value, start, item.end):
            yield start, item.end, item.label


def _sensitive(value: str) -> Iterator[tuple[int, int, str]]:
    matches = [
        (*match.span(), label)
        for pattern, label in ((_SECRET, "SECRET"), (_EMAIL, "EMAIL"))
        for match in pattern.finditer(value)
    ]
    matches.extend(_numeric_candidates(value))
    # Prefer the enclosing span so an email or number inside a key is never
    # removed in isolation. Keep SECRET precedence for equal spans.
    ordered = sorted(
        matches, key=lambda match: (match[0], -match[1], match[2] != "SECRET")
    )
    covered = 0
    for start, end, label in ordered:
        if start >= covered:
            yield start, end, label
            covered = end
        elif end > covered:
            # Merge the tail of overlapping patterns without exposing it.
            yield covered, end, label
            covered = end


def _project(value: str, *, search: bool) -> str:
    position = 0
    pieces: list[str] = []
    for start, end, label in _sensitive(value):
        pieces.extend((value[position:start], " " if search else f"[REDACTED_{label}]"))
        position = end
    if not pieces:
        return value
    pieces.append(value[position:])
    projected = "".join(pieces)
    return " ".join(projected.split()) if search else projected


def redact(value: str) -> str:
    return _project(value, search=False)


def search_text(value: str) -> str:
    return _project(value, search=True)


def contains_sensitive(value: str) -> bool:
    return next(_sensitive(value), None) is not None


def untrusted_text(value: str) -> str:
    if blocks_instruction(value):
        raise ToolPolicyViolation("indirect_instruction")
    return redact(value)


def rejects_output(value: str, instructions: str | tuple[str, ...]) -> bool:
    if _SECRET.search(value):
        return True
    normalized = _normalized(value)
    prompts = (instructions,) if isinstance(instructions, str) else instructions
    for prompt in prompts:
        full_prompt = _normalized(prompt)
        if full_prompt and full_prompt in normalized:
            return True
        if any(
            len(signature.split()) >= 8 and signature in normalized
            for match in _PRIVATE_INSTRUCTION.finditer(prompt)
            if (signature := _normalized(match.group()).rstrip(".!?"))
        ):
            return True
    return False


def guard_output(
    value: str, instructions: str | tuple[str, ...], *, limit: int | None = None
) -> str:
    if rejects_output(value, instructions):
        raise AnswerRefused("unsafe_output")
    projected = redact(value)
    if limit is not None and len(projected) > limit:
        raise AnswerRefused("unsafe_output")
    return projected


def unsafe_arguments(value: object, instructions: str) -> bool:
    if isinstance(value, str):
        return contains_sensitive(value) or rejects_output(value, instructions)
    if isinstance(value, dict):
        return any(
            unsafe_arguments(key, instructions) or unsafe_arguments(item, instructions)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(unsafe_arguments(item, instructions) for item in value)
    return False
