from pathlib import Path

import pytest

from app.ingestion import (
    DEFAULT_MAX_CHUNK_CHARS,
    PolicyIngestionError,
    load_policy_chunks,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = PROJECT_ROOT / "policies"


def _raw_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def test_discovers_all_ten_policy_documents_and_filename_ids() -> None:
    chunks = load_policy_chunks(POLICIES_DIR)
    files = sorted(POLICIES_DIR.glob("*.md"), key=lambda path: path.name)

    assert len(files) == 10
    assert {chunk.source_file for chunk in chunks} == {path.name for path in files}
    assert {chunk.doc_id for chunk in chunks} == {path.stem for path in files}
    assert len({chunk.doc_id for chunk in chunks}) == 10


def test_parses_numbered_headings_and_keeps_content_with_its_section() -> None:
    chunks = load_policy_chunks(POLICIES_DIR)
    annual_leave = [chunk for chunk in chunks if chunk.doc_id == "01_annual_leave_policy"]

    sections = [(chunk.section, chunk.title) for chunk in annual_leave]
    assert sections == [
        ("1", "Purpose"),
        ("2", "Eligibility"),
        ("3", "Entitlement"),
        ("4", "Requesting leave"),
        ("5", "Carrying over leave"),
        ("6", "Leaving the company"),
    ]
    assert "how much paid annual leave" in annual_leave[0].text
    assert "PeopleHub portal" in annual_leave[3].text
    assert "PeopleHub portal" not in annual_leave[2].text
    assert all(chunk.source_file == "01_annual_leave_policy.md" for chunk in annual_leave)


def test_extracted_text_is_traceable_to_original_source() -> None:
    chunks = load_policy_chunks(POLICIES_DIR)
    sources = {
        path.name: _raw_text(path)
        for path in POLICIES_DIR.glob("*.md")
    }

    assert all(chunk.text in sources[chunk.source_file] for chunk in chunks)


def test_long_sections_are_split_without_losing_or_altering_text(
    tmp_path: Path,
) -> None:
    source = (
        "# Example Policy\n"
        "## 1 Long section\n"
        "First paragraph has exact wording.\n\n"
        "Second paragraph has punctuation: ; and, commas.\n"
        "A deliberately long final line " + ("preserved text " * 12) + ".\n"
        "## 2 Short section\n"
        "Short text.\n"
    )
    path = tmp_path / "01_example.md"
    path.write_text(source, encoding="utf-8", newline="")

    chunks = load_policy_chunks(tmp_path, max_chunk_chars=45)

    long_chunks = [chunk for chunk in chunks if chunk.section == "1"]
    original_body = source.split("## 1 Long section\n", 1)[1].split(
        "## 2 Short section\n", 1
    )[0]
    assert len(long_chunks) > 1
    assert all(len(chunk.text) <= 45 for chunk in long_chunks)
    assert "".join(chunk.text for chunk in long_chunks) == original_body
    assert all(
        (chunk.doc_id, chunk.title, chunk.source_file)
        == ("01_example", "Long section", "01_example.md")
        for chunk in long_chunks
    )


def test_short_sections_are_not_split_unnecessarily(tmp_path: Path) -> None:
    source = "# Example\n## 1 Brief\nA short body.\n## 2 Next\nAlso short."
    (tmp_path / "brief.md").write_text(source, encoding="utf-8", newline="")

    chunks = load_policy_chunks(tmp_path, max_chunk_chars=DEFAULT_MAX_CHUNK_CHARS)

    assert [(chunk.section, chunk.title) for chunk in chunks] == [
        ("1", "Brief"),
        ("2", "Next"),
    ]
    assert all(len(chunk.text) <= DEFAULT_MAX_CHUNK_CHARS for chunk in chunks)


def test_file_and_chunk_order_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "b_policy.md").write_text(
        "## 1 B\nB section.\n## 2 Second\nMore B.\n",
        encoding="utf-8",
        newline="",
    )
    (tmp_path / "a_policy.md").write_text(
        "## 1 A\nA section.\n",
        encoding="utf-8",
        newline="",
    )

    first = load_policy_chunks(tmp_path)
    second = load_policy_chunks(tmp_path)

    assert first == second
    assert [(chunk.doc_id, chunk.section) for chunk in first] == [
        ("a_policy", "1"),
        ("b_policy", "1"),
        ("b_policy", "2"),
    ]


def test_missing_directory_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="Policies directory does not exist"):
        load_policy_chunks(missing)


def test_empty_policy_directory_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No Markdown policy documents"):
        load_policy_chunks(tmp_path)


def test_document_without_numbered_sections_raises_clear_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "unstructured.md").write_text(
        "# Title\n## Introduction\nNo numbered heading.\n",
        encoding="utf-8",
        newline="",
    )

    with pytest.raises(
        PolicyIngestionError,
        match="contains no recognizable numbered level-two sections",
    ):
        load_policy_chunks(tmp_path)


def test_unreadable_utf8_document_raises_clear_error(tmp_path: Path) -> None:
    (tmp_path / "invalid_encoding.md").write_bytes(b"\xff\xfe")

    with pytest.raises(PolicyIngestionError, match="Unable to read policy document"):
        load_policy_chunks(tmp_path)
