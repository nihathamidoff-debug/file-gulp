import os
import subprocess
import sys
import fitz
import pytest

from src.pdf_parser import extract_text_from_pdf


@pytest.fixture
def sample_multipage_pdf(tmp_path):
    """Programmatically generate a 3-page test PDF with known text."""
    pdf_path = str(tmp_path / "sample_multipage.pdf")
    doc = fitz.open()

    # Page 1
    page1 = doc.new_page()
    page1.insert_text((50, 72), "First page: Legal preamble and background.")

    # Page 2
    page2 = doc.new_page()
    page2.insert_text((50, 72), "Second page: Academic methodology and analysis.")

    # Page 3: Blank page without extractable text
    doc.new_page()

    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def invalid_pdf_file(tmp_path):
    """Create a corrupt, non-PDF file with a .pdf extension."""
    corrupt_path = str(tmp_path / "corrupt.pdf")
    with open(corrupt_path, "wb") as f:
        f.write(b"NOT_A_VALID_PDF_HEADER_OR_CONTENT")
    return corrupt_path


def test_valid_multipage_pdf_extraction(sample_multipage_pdf):
    """Test page count, ordering, and known text extraction from valid PDF."""
    result = extract_text_from_pdf(sample_multipage_pdf)

    assert result["success"] is True
    assert result["error"] is None
    assert result["page_count"] == 3
    assert len(result["pages"]) == 3

    # Check page 1
    p1 = result["pages"][0]
    assert p1["page_number"] == 1
    assert p1["has_text"] is True
    assert "Legal preamble and background" in p1["text"]

    # Check page 2
    p2 = result["pages"][1]
    assert p2["page_number"] == 2
    assert p2["has_text"] is True
    assert "Academic methodology and analysis" in p2["text"]

    # Check page 3 (blank page)
    p3 = result["pages"][2]
    assert p3["page_number"] == 3
    assert p3["has_text"] is False
    assert p3["text"].strip() == ""


def test_nonexistent_file_path(tmp_path):
    """Test handling of an invalid or nonexistent file path."""
    nonexistent = str(tmp_path / "does_not_exist.pdf")
    result = extract_text_from_pdf(nonexistent)

    assert result["success"] is False
    assert "File not found" in result["error"]
    assert result["page_count"] == 0
    assert result["pages"] == []


def test_corrupt_or_invalid_pdf(invalid_pdf_file):
    """Test handling of a file that cannot be opened as a valid PDF."""
    result = extract_text_from_pdf(invalid_pdf_file)

    assert result["success"] is False
    assert result["error"] is not None
    assert result["page_count"] == 0
    assert result["pages"] == []


def test_cli_execution_with_pdf(sample_multipage_pdf):
    """Verify that app.py CLI correctly displays extracted pages when given a PDF path."""
    result = subprocess.run(
        [sys.executable, "app.py", sample_multipage_pdf],
        capture_output=True,
        text=True,
        check=True
    )
    assert "Academic PDF Translator - Project Foundation Initialized" in result.stdout
    assert "Extracted 3 page(s)" in result.stdout
    assert "Page 1" in result.stdout
    assert "Legal preamble and background" in result.stdout
    assert "Page 2" in result.stdout
    assert "Academic methodology and analysis" in result.stdout
    assert "Page 3" in result.stdout
    assert "[No extractable text found on this page]" in result.stdout


def test_cli_execution_with_invalid_file(tmp_path):
    """Verify that app.py CLI reports errors and exits with non-zero code on missing files."""
    missing_file = str(tmp_path / "missing.pdf")
    result = subprocess.run(
        [sys.executable, "app.py", missing_file],
        capture_output=True,
        text=True
    )
    assert result.returncode != 0
    assert "Error:" in result.stderr


def test_azerbaijani_characters_extraction(tmp_path):
    """Verify that Azerbaijani Latin characters and words are extracted with 100% fidelity."""
    from samples.generate_sample import get_system_unicode_font

    try:
        font_path = get_system_unicode_font()
    except FileNotFoundError:
        pytest.skip("No suitable Unicode font found on the host system.")

    pdf_path = str(tmp_path / "azerbaijani_test.pdf")
    doc = fitz.open()
    page = doc.new_page()

    example_phrase = "Maddə 1. Qanunun məqsədi və hüquqi əsasları."
    all_az_chars = "ə, Ə, ı, İ, ö, Ö, ü, Ü, ş, Ş, ç, Ç, ğ, Ğ"
    full_text = f"{example_phrase}\n{all_az_chars}"

    page.insert_font(fontname="az_font", fontfile=font_path)
    page.insert_text((50, 72), full_text, fontname="az_font")
    doc.save(pdf_path)
    doc.close()

    result = extract_text_from_pdf(pdf_path)
    assert result["success"] is True
    assert result["page_count"] == 1

    extracted_text = result["pages"][0]["text"].strip()
    assert example_phrase in extracted_text

    required_chars = ["ə", "Ə", "ı", "İ", "ö", "Ö", "ü", "Ü", "ş", "Ş", "ç", "Ç", "ğ", "Ğ"]
    for char in required_chars:
        assert char in extracted_text, f"Character '{char}' was not preserved in extracted text."


def test_cli_execution_with_azerbaijani_sample():
    """Verify that app.py CLI correctly displays Azerbaijani characters without corruption."""
    sample_path = "samples/sample.pdf"
    if not os.path.exists(sample_path):
        pytest.skip(f"Sample file '{sample_path}' does not exist.")

    result = subprocess.run(
        [sys.executable, "app.py", sample_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True
    )
    assert "Maddə 1. Qanunun məqsədi və hüquqi əsasları." in result.stdout
    assert "Maddə 2. Əsas anlayışlar və təriflər." in result.stdout
    assert "·" not in result.stdout

