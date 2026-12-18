import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.domain.documents import require_valid_text
from app.domain.retrieval import EmbeddingProfile

BODY_BYTES = 768
OVERLAP_BYTES = 96
HEADER_BYTES = 128
MAX_CHUNKS = 4096

_LINES = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")
_HEADING = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)(.*)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_RUNS = re.compile(r"\s+|\S+")


@dataclass(frozen=True)
class Chunk:
    header: str
    body: str


def _lines(text: str) -> Iterator[str]:
    for match in _LINES.finditer(text):
        yield match[0]


def _codepoint_start(data: bytes, offset: int) -> bool:
    return offset == len(data) or data[offset] & 0xC0 != 0x80


def _prefix_end(data: bytes, limit: int) -> int:
    end = min(limit, len(data))
    while not _codepoint_start(data, end):
        end -= 1
    return end


def _sections(content: str) -> Iterator[tuple[tuple[str, ...], list[str]]]:
    headings: dict[int, str] = {}
    blocks: list[str] = []
    block: list[str] = []
    fence = ""
    after_blank = False

    for line in _lines(content):
        syntax = line.rstrip("\r\n")
        marker = _FENCE.fullmatch(syntax)
        if fence:
            block.append(line)
            if marker and marker[1].startswith(fence) and not marker[2].strip(" \t"):
                blocks.append("".join(block))
                block.clear()
                fence = ""
            continue

        heading = _HEADING.fullmatch(syntax)
        if heading:
            if block:
                blocks.append("".join(block))
                block.clear()
            if blocks:
                yield tuple(headings.values()), blocks
            blocks = []
            level = len(heading[1])
            headings = {
                depth: label for depth, label in headings.items() if depth < level
            }
            headings[level] = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
            block.append(line)
            after_blank = False
        elif marker and (marker[1][0] == "~" or "`" not in marker[2]):
            if block:
                blocks.append("".join(block))
            block = [line]
            fence = marker[1]
            after_blank = False
        else:
            blank = not line.strip()
            if block and after_blank and not blank:
                blocks.append("".join(block))
                block.clear()
            block.append(line)
            after_blank = blank
    if block:
        blocks.append("".join(block))
    if blocks:
        yield tuple(headings.values()), blocks


def _units(block: str) -> Iterator[bytes]:
    encoded = block.encode()
    if len(encoded) <= BODY_BYTES:
        yield encoded
        return
    for line in _lines(block):
        encoded = line.encode()
        if len(encoded) <= BODY_BYTES:
            yield encoded
            continue
        for match in _RUNS.finditer(line):
            run = match[0].encode()
            start = 0
            while start < len(run):
                end = _prefix_end(run, start + BODY_BYTES)
                yield run[start:end]
                start = end


def _fresh_spans(blocks: list[str]) -> Iterator[bytes]:
    span = bytearray()
    for block in blocks:
        for unit in _units(block):
            if len(span) + len(unit) > BODY_BYTES:
                yield bytes(span)
                span.clear()
            span.extend(unit)
    if span:
        yield bytes(span)


def split_document(
    title: str, content: str, profile: EmbeddingProfile
) -> tuple[Chunk, ...]:
    if (profile.chunking, profile.header) != (
        "sections-v1-768-96",
        "title-path-v1-128",
    ):
        raise ValueError("unsupported_preprocessing")
    require_valid_text(title)
    require_valid_text(content)
    chunks: list[Chunk] = []
    for path, blocks in _sections(content):
        components = (" ".join(label.split()) for label in (title, *path))
        encoded_header = " / ".join(filter(None, components)).encode()
        header = encoded_header[: _prefix_end(encoded_header, HEADER_BYTES)].decode()
        previous = b""
        for fresh in _fresh_spans(blocks):
            if not fresh.decode().strip():
                previous = b""
                continue
            if len(chunks) == MAX_CHUNKS:
                raise ValueError("too_many_chunks")
            room = min(OVERLAP_BYTES, BODY_BYTES - len(fresh))
            start = max(0, len(previous) - room)
            while not _codepoint_start(previous, start):
                start += 1
            overlap = previous[start:].decode()
            chunks.append(Chunk(header, overlap + fresh.decode()))
            previous = fresh
    if not chunks:
        raise ValueError("no_chunks")
    return tuple(chunks)
