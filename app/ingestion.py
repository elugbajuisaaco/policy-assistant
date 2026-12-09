"""Load Markdown policy documents and split their numbered sections into chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_CHUNK_CHARS = 1000

_SECTION_HEADING = re.compile(
    r"^##[ \t]+(?P<number>\d+)\.?[ \t]+(?P<title>.+?)[ \t]*$"
)
_PARAGRAPH_BREAK = re.compile(r"(?:\r?\n){2}")
_LINE_BREAK = re.compile(r"\r\n|\n|\r")
_WORD_BREAK = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class PolicyChunk:
    """A contiguous source-text chunk with its policy section metadata."""

    doc_id: str
    section: str
    title: str
    text: str
    source_file: str


class PolicyIngestionError(Exception):
    """Raised when a policy document cannot be parsed for ingestion."""


def _find_split_point(text: str, start: int, limit: int, min_point: int) -> int:
    """Choose a natural split at or before limit, falling back to a hard split."""
    for boundary_pattern in (_PARAGRAPH_BREAK, _LINE_BREAK, _WORD_BREAK):
        matches = list(boundary_pattern.finditer(text, start, limit))
        eligible = [match.end() for match in matches if match.end() >= min_point]
        if eligible:
            return eligible[-1]
    return limit


def _split_text(text: str, max_chunk_chars: int) -> list[str]:
    """Split text into contiguous pieces without changing any source characters."""
    if len(text) <= max_chunk_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        limit = min(start + max_chunk_chars, len(text))
        if limit == len(text):
            chunks.append(text[start:])
            break
        min_point = start + max(1, max_chunk_chars // 2)
        end = _find_split_point(text, start, limit, min_point)
        chunks.append(text[start:end])
        start = end
    return chunks


def _parse_document(path: Path, max_chunk_chars: int) -> list[PolicyChunk]:
    """Parse one UTF-8 Markdown document into section chunks."""
    try:
        with path.open("r", encoding="utf-8", newline="") as policy_file:
            source = policy_file.read()
    except (OSError, UnicodeError) as error:
        raise PolicyIngestionError(
            f"Unable to read policy document '{path}': {error}"
        ) from error

    section_starts: list[tuple[int, str, str, int]] = []
    offset = 0
    for line in source.splitlines(keepends=True):
        heading = _SECTION_HEADING.fullmatch(line.rstrip("\r\n"))
        if heading:
            section_starts.append(
                (
                    offset,
                    heading.group("number"),
                    heading.group("title"),
                    offset + len(line),
                )
            )
        offset += len(line)

    if not section_starts:
        raise PolicyIngestionError(
            f"Policy document '{path}' contains no recognizable numbered "
            "level-two sections (expected headings like '## 1 Title')."
        )

    doc_id = path.stem
    chunks: list[PolicyChunk] = []
    for index, (_, section, title, content_start) in enumerate(section_starts):
        content_end = (
            section_starts[index + 1][0]
            if index + 1 < len(section_starts)
            else len(source)
        )
        content = source[content_start:content_end]
        for text_chunk in _split_text(content, max_chunk_chars):
            chunks.append(
                PolicyChunk(
                    doc_id=doc_id,
                    section=section,
                    title=title,
                    text=text_chunk,
                    source_file=path.name,
                )
            )
    return chunks


def load_policy_chunks(
    policies_dir: str | Path,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[PolicyChunk]:
    """Discover policy Markdown files and return their section text in chunks.

    Files and sections are processed in deterministic filename/source order.
    Chunk text is always an unchanged, contiguous substring of its source file.
    """
    if max_chunk_chars < 1:
        raise ValueError("max_chunk_chars must be a positive integer.")

    directory = Path(policies_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Policies directory does not exist: '{directory}'")
    if not directory.is_dir():
        raise NotADirectoryError(f"Policies path is not a directory: '{directory}'")

    policy_files = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".md"
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not policy_files:
        raise FileNotFoundError(
            f"No Markdown policy documents found in: '{directory}'"
        )

    chunks: list[PolicyChunk] = []
    for policy_file in policy_files:
        chunks.extend(_parse_document(policy_file, max_chunk_chars))
    return chunks
