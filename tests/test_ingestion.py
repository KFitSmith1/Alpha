from pathlib import Path

from centurion.ingestion import parse_markdown_note, parse_vault
from centurion.ingestion.chunker import split_paragraphs
from centurion.models import SourceType


def test_markdown_note_chunks_carry_citation_metadata(fixtures_dir: Path):
    vault = fixtures_dir / "vault"
    chunks = parse_markdown_note(vault / "Finance" / "Loan Requirements.md", vault)
    assert chunks, "note should produce chunks"

    eligibility = next(c for c in chunks if c.metadata.section_heading == "Eligibility")
    m = eligibility.metadata
    assert m.source_type == SourceType.obsidian
    assert m.title == "Loan Requirements"
    assert m.folder == "Finance"
    assert "finance" in m.tags
    assert m.block_id == "eligibility-rule" or "credit score" in eligibility.text
    assert m.created_at is not None and m.modified_at is not None

    label = eligibility.citation_label()
    assert 'Obsidian note "Loan Requirements"' in label
    assert 'heading "Eligibility"' in label


def test_draft_notes_are_excluded(fixtures_dir: Path):
    vault = fixtures_dir / "vault"
    chunks = list(parse_vault(vault))
    assert chunks
    assert all("never be indexed" not in c.text for c in chunks)
    assert all("draft" not in c.metadata.tags for c in chunks)


def test_chunker_merges_small_and_splits_large_paragraphs():
    small = "Short one.\n\nShort two.\n\nShort three."
    merged = split_paragraphs(small)
    assert len(merged) == 1  # tiny paragraphs merge

    big = " ".join(f"Sentence number {i} fills space." for i in range(120))
    parts = split_paragraphs(big)
    assert len(parts) > 1
    assert all(len(p) <= 1400 for p in parts)


def test_parse_vault_includes_pdfs_under_raw(tmp_path: Path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "raw").mkdir(parents=True)
    (vault / "note.md").write_text("# Title\n\nNote body.", encoding="utf-8")
    pdf_path = vault / "raw" / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    seen: list[Path] = []

    def fake_parse_pdf(path: Path):
        seen.append(path)
        return []

    monkeypatch.setattr("centurion.ingestion.markdown.parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(
        "centurion.ingestion.markdown.get_settings",
        lambda: type(
            "S",
            (),
            {"exclude_folders": {"raw", "archive"}, "exclude_tags": set()},
        )(),
    )
    list(parse_vault(vault))
    assert seen == [pdf_path]


def test_parse_vault_skips_pdfs_in_hidden_folders(tmp_path: Path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / ".obsidian" / "hidden.pdf").write_bytes(b"%PDF-1.4")

    seen: list[Path] = []

    def fake_parse_pdf(path: Path):
        seen.append(path)
        return []

    monkeypatch.setattr("centurion.ingestion.markdown.parse_pdf", fake_parse_pdf)
    list(parse_vault(vault))
    assert seen == []


def test_parse_vault_still_indexes_pdfs_in_excluded_note_folders(tmp_path: Path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "archive").mkdir(parents=True)
    (vault / "archive" / "old.pdf").write_bytes(b"%PDF-1.4")

    seen: list[Path] = []

    def fake_parse_pdf(path: Path):
        seen.append(path)
        return []

    monkeypatch.setattr("centurion.ingestion.markdown.parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(
        "centurion.ingestion.markdown.get_settings",
        lambda: type(
            "S",
            (),
            {"exclude_folders": {"archive"}, "exclude_tags": set()},
        )(),
    )
    chunks = list(parse_vault(vault))
    assert seen == [vault / "archive" / "old.pdf"]
    assert chunks == []


def test_pdf_parsing_records_pages(tmp_path: Path):
    from pypdf import PdfWriter

    pdf_path = tmp_path / "doc.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as f:
        writer.write(f)

    from centurion.ingestion import parse_pdf

    chunks = parse_pdf(pdf_path)  # blank page -> no text -> no chunks, but no crash
    assert chunks == []
