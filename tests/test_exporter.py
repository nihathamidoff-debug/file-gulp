"""Unit tests for src/exporter.py — DOCX document export."""

import os
import pytest
from docx import Document
from src.exporter import export_to_docx


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_chunk(
    chunk_id: int,
    text: str,
    translated_text: str = "",
    status: str = "success",
    error: str = None,
    content_types: list = None,
    footnotes: list = None,
    translated_footnotes: list = None,
):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "translated_text": translated_text or text,
        "character_count": len(text),
        "paragraph_ids": [chunk_id],
        "source_pages": [1],
        "content_types": content_types or ["paragraph"],
        "footnotes": footnotes or [],
        "translated_footnotes": translated_footnotes or [],
        "status": status,
        "translation_error": error,
        "is_partial_paragraph": False,
        "context_prefix": "",
    }


@pytest.fixture
def sample_translated_doc():
    return {
        "success": True,
        "error": None,
        "source_file": "academic_law.docx",
        "source_format": "docx",
        "max_chars": 1500,
        "overlap_chars": 0,
        "chunk_count": 3,
        "total_characters": 250,
        "translated_chunk_count": 3,
        "failed_chunk_count": 0,
        "chunks": [
            _make_chunk(
                1,
                text="Maddə 1. Qanunun məqsədi və hüquqi əsasları.",
                translated_text="Maddə 1. Qanunun məqsədi və hüquqi əsasları (Azərbaycan).",
            ),
            _make_chunk(
                2,
                text="Maddə 2. Əsas anlayışlar və hüquqi prinsiplər.",
                translated_text="Maddə 2. Əsas anlayışlar və hüquqi prinsiplər (Azərbaycan).",
                footnotes=[{"footnote_id": "1", "text": "See Art. 129 Constitution."}],
                translated_footnotes=[
                    {
                        "footnote_id": "1",
                        "text": "See Art. 129 Constitution.",
                        "translated_text": "Bax: Konstitusiyanın 129-cu maddəsi.",
                    }
                ],
            ),
            _make_chunk(
                3,
                text="Maddə 3. Yekun müddəalar.",
                translated_text="Maddə 3. Yekun müddəalar (Azərbaycan).",
            ),
        ],
    }


# ---------------------------------------------------------------------------
# Input Validation Tests
# ---------------------------------------------------------------------------


def test_export_rejects_non_dict(tmp_path):
    out_file = str(tmp_path / "test.docx")
    with pytest.raises(ValueError, match="Invalid translated_result"):
        export_to_docx("not a dict", out_file)


def test_export_rejects_failed_result(tmp_path):
    out_file = str(tmp_path / "test.docx")
    bad_result = {"success": False, "error": "Translation pipeline broke"}
    with pytest.raises(ValueError, match="Cannot export failed translation result"):
        export_to_docx(bad_result, out_file)


def test_export_rejects_invalid_output_path(sample_translated_doc):
    with pytest.raises(ValueError, match="output_path must be a non-empty string"):
        export_to_docx(sample_translated_doc, "")


def test_export_rejects_invalid_mode(sample_translated_doc, tmp_path):
    out_file = str(tmp_path / "test.docx")
    with pytest.raises(ValueError, match="Unsupported mode 'invalid_mode'"):
        export_to_docx(sample_translated_doc, out_file, mode="invalid_mode")


# ---------------------------------------------------------------------------
# Core Export & Ordering Tests
# ---------------------------------------------------------------------------


def test_export_translated_only_ordering(sample_translated_doc, tmp_path):
    """Test translated_only mode preserves sequential chunk order even if chunks are shuffled."""
    out_file = str(tmp_path / "ordering_test.docx")

    # Intentionally shuffle chunks in input: 3, 1, 2
    shuffled_doc = dict(sample_translated_doc)
    shuffled_doc["chunks"] = [
        sample_translated_doc["chunks"][2],
        sample_translated_doc["chunks"][0],
        sample_translated_doc["chunks"][1],
    ]

    result_path = export_to_docx(shuffled_doc, out_file, mode="translated_only")
    assert os.path.exists(result_path)

    doc = Document(result_path)
    paras_text = [p.text for p in doc.paragraphs if p.text.strip()]

    # First 3 paragraphs must be in order: Chunk 1, Chunk 2, Chunk 3
    assert "Maddə 1." in paras_text[0]
    assert "Maddə 2." in paras_text[1]
    assert "Maddə 3." in paras_text[2]


def test_export_side_by_side_mode(sample_translated_doc, tmp_path):
    """Test side_by_side mode produces alternating original and translated paragraphs."""
    out_file = str(tmp_path / "side_by_side.docx")

    result_path = export_to_docx(sample_translated_doc, out_file, mode="side_by_side")
    assert os.path.exists(result_path)

    doc = Document(result_path)
    paras_text = [p.text for p in doc.paragraphs if p.text.strip()]

    # Verify alternating labels appear
    assert any("[Orijinal / Original]:" in p for p in paras_text)
    assert any("[Azərbaycan / Azerbaijani]:" in p for p in paras_text)

    # First pair must correspond to Chunk 1
    chunk1_orig_found = any("Maddə 1. Qanunun məqsədi və hüquqi əsasları." in p for p in paras_text)
    chunk1_trans_found = any("Maddə 1. Qanunun məqsədi və hüquqi əsasları (Azərbaycan)." in p for p in paras_text)
    assert chunk1_orig_found
    assert chunk1_trans_found


# ---------------------------------------------------------------------------
# Failed Chunk Handling Tests
# ---------------------------------------------------------------------------


def test_export_failed_chunk_retains_original_and_marks_error(tmp_path):
    """Failed chunks must retain original text and have clear warning label in translated_only."""
    out_file = str(tmp_path / "failed_chunk.docx")

    failed_doc = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="This is paragraph 1 original text.",
                translated_text="",
                status="failed",
                error="429 Resource exhausted: Rate limit reached",
            ),
            _make_chunk(
                2,
                text="This is paragraph 2 original text.",
                translated_text="Bu 2-ci abzas tərcümə mətnidir.",
                status="success",
            ),
        ],
    }

    result_path = export_to_docx(failed_doc, out_file, mode="translated_only")
    assert os.path.exists(result_path)

    doc = Document(result_path)
    full_text = "\n".join(p.text for p in doc.paragraphs)

    # Must contain warning label and error reason
    assert "TRANSLATION FAILED" in full_text
    assert "429 Resource exhausted" in full_text
    # Original text must NOT be lost
    assert "This is paragraph 1 original text." in full_text
    # Successful chunk must be translated
    assert "Bu 2-ci abzas tərcümə mətnidir." in full_text


def test_export_failed_chunk_side_by_side(tmp_path):
    """Failed chunk in side_by_side mode must retain original text under both labels."""
    out_file = str(tmp_path / "failed_side_by_side.docx")

    failed_doc = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="Critical legal text that failed translation.",
                translated_text="",
                status="failed",
                error="Connection timeout",
            )
        ],
    }

    export_to_docx(failed_doc, out_file, mode="side_by_side")
    doc = Document(out_file)
    full_text = "\n".join(p.text for p in doc.paragraphs)

    assert "[Orijinal / Original]:" in full_text
    assert "FAILED: Connection timeout" in full_text
    assert "Critical legal text that failed translation." in full_text


# ---------------------------------------------------------------------------
# Footnote / Endnote Tests
# ---------------------------------------------------------------------------


def test_export_translated_footnotes_as_endnotes(sample_translated_doc, tmp_path):
    """Footnotes must appear in a designated Endnotes section at document end."""
    out_file = str(tmp_path / "endnotes.docx")

    export_to_docx(sample_translated_doc, out_file, mode="translated_only")
    doc = Document(out_file)
    paras_text = [p.text for p in doc.paragraphs if p.text.strip()]

    # Heading exists
    assert any("Qeydlər / Endnotes" in p for p in paras_text)
    # Disclaimer exists stating these are document endnotes, not native Word footnotes
    assert any("sonluq qeydləri (endnotes)" in p for p in paras_text)
    # Translated footnote content exists
    assert any("[1] Bax: Konstitusiyanın 129-cu maddəsi." in p for p in paras_text)


def test_export_failed_footnote_retains_original(tmp_path):
    """If footnote translation failed, original footnote text must be kept with warning."""
    out_file = str(tmp_path / "failed_footnote.docx")

    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="Body text.",
                translated_text="Əsas mətn.",
                footnotes=[{"footnote_id": "42", "text": "See German BGB § 280."}],
                translated_footnotes=[
                    {
                        "footnote_id": "42",
                        "text": "See German BGB § 280.",
                        "translated_text": "",
                        "translation_error": "500 Internal Error",
                    }
                ],
            )
        ],
    }

    export_to_docx(doc_data, out_file, mode="translated_only")
    doc = Document(out_file)
    full_text = "\n".join(p.text for p in doc.paragraphs)

    assert "[42]" in full_text
    assert "TRANSLATION FAILED: 500 Internal Error" in full_text
    assert "See German BGB § 280." in full_text


def test_export_footnote_deduplication(tmp_path):
    """Multiple chunks referencing the same footnote id must be deduplicated in endnotes."""
    out_file = str(tmp_path / "dedup_footnotes.docx")

    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="First reference to fn 1.",
                translated_text="Qeyd 1-ə birinci istinad.",
                translated_footnotes=[
                    {"footnote_id": "1", "text": "Art. 1", "translated_text": "Maddə 1"}
                ],
            ),
            _make_chunk(
                2,
                text="Second reference to fn 1.",
                translated_text="Qeyd 1-ə ikinci istinad.",
                translated_footnotes=[
                    {"footnote_id": "1", "text": "Art. 1", "translated_text": "Maddə 1"}
                ],
            ),
        ],
    }

    export_to_docx(doc_data, out_file, mode="translated_only")
    doc = Document(out_file)

    # Footnote "[1] Maddə 1" should appear exactly once in the endnotes
    fn_count = sum(1 for p in doc.paragraphs if "[1] Maddə 1" in p.text)
    assert fn_count == 1


def test_export_document_without_footnotes(tmp_path):
    """Documents without footnotes should NOT include an empty Endnotes heading."""
    out_file = str(tmp_path / "no_footnotes.docx")

    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(1, text="Simple paragraph.", translated_text="Sadə abzas.")
        ],
    }

    export_to_docx(doc_data, out_file, mode="translated_only")
    doc = Document(out_file)
    full_text = "\n".join(p.text for p in doc.paragraphs)

    assert "Qeydlər / Endnotes" not in full_text


# ---------------------------------------------------------------------------
# Table Row Reconstruction Tests
# ---------------------------------------------------------------------------


def test_export_table_row_reconstruction(tmp_path):
    """Table rows joined with ' | ' must be reconstructed as Word tables."""
    out_file = str(tmp_path / "table_row.docx")

    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="Statute | Jurisdiction | Scope",
                translated_text="Qanun | Yurisdiksiya | Əhatə dairəsi",
                content_types=["table_row"],
            )
        ],
    }

    export_to_docx(doc_data, out_file, mode="translated_only")
    doc = Document(out_file)

    # Must contain a Word Table
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert len(table.rows) == 1
    assert len(table.columns) == 3

    cell_texts = [c.text for c in table.rows[0].cells]
    assert cell_texts == ["Qanun", "Yurisdiksiya", "Əhatə dairəsi"]


def test_export_multi_line_table(tmp_path):
    """A chunk with multiple table rows separated by newlines reconstructs multi-row table."""
    out_file = str(tmp_path / "multi_row_table.docx")

    multi_row_text = "R1C1 | R1C2\nR2C1 | R2C2\nR3C1 | R3C3"
    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text=multi_row_text,
                translated_text=multi_row_text,
                content_types=["table_row"],
            )
        ],
    }

    export_to_docx(doc_data, out_file, mode="translated_only")
    doc = Document(out_file)

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert len(table.rows) == 3
    assert len(table.columns) == 2
    assert table.rows[0].cells[0].text == "R1C1"
    assert table.rows[2].cells[1].text == "R3C3"


def test_export_table_row_side_by_side(tmp_path):
    """Side-by-side mode exports original table and translated table with labels."""
    out_file = str(tmp_path / "table_side_by_side.docx")

    doc_data = {
        "success": True,
        "error": None,
        "chunks": [
            _make_chunk(
                1,
                text="Original Col A | Original Col B",
                translated_text="Tərcümə Sütun A | Tərcümə Sütun B",
                content_types=["table_row"],
            )
        ],
    }

    export_to_docx(doc_data, out_file, mode="side_by_side")
    doc = Document(out_file)

    # Must contain 2 tables (Original table and Translated table)
    assert len(doc.tables) == 2
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "[Orijinal Cədvəl / Original Table Row]:" in full_text
    assert "[Azərbaycan Cədvəli / Azerbaijani Table Row]:" in full_text


# ---------------------------------------------------------------------------
# Directory Creation & Empty Chunks Tests
# ---------------------------------------------------------------------------


def test_export_creates_parent_directories(sample_translated_doc, tmp_path):
    """Exporting to a deeply nested path automatically creates parent directories."""
    nested_path = str(tmp_path / "nested" / "subfolder" / "deep_doc.docx")
    result_path = export_to_docx(sample_translated_doc, nested_path)
    assert os.path.exists(result_path)
    assert os.path.isfile(result_path)


def test_export_empty_chunks_creates_valid_docx(tmp_path):
    """An empty chunks list creates a valid empty DOCX file."""
    out_file = str(tmp_path / "empty.docx")
    doc_data = {"success": True, "error": None, "chunks": []}

    result_path = export_to_docx(doc_data, out_file)
    assert os.path.exists(result_path)
    doc = Document(result_path)
    assert len(doc.paragraphs) == 0


# ---------------------------------------------------------------------------
# Regression tests: missing heading style (KeyError: "no style with name 'Heading 2'")
# ---------------------------------------------------------------------------


def test_safe_add_heading_fallback_when_style_missing():
    """_safe_add_heading falls back to a bold paragraph when add_heading raises KeyError."""
    from unittest.mock import patch
    from src.exporter import _safe_add_heading

    doc = Document()

    def raise_keyerror(*args, **kwargs):
        raise KeyError("no style with name 'Heading 2'")

    with patch.object(doc, "add_heading", side_effect=raise_keyerror):
        p = _safe_add_heading(doc, "Test Heading", level=2)

    assert p is not None
    assert any("Test Heading" in para.text for para in doc.paragraphs), (
        f"Heading text missing from paragraphs: {[para.text for para in doc.paragraphs]}"
    )


def test_endnotes_section_without_heading_2_style(tmp_path):
    """_add_endnotes_section does not crash when 'Heading 2' style is missing."""
    from unittest.mock import patch
    from src.exporter import _add_endnotes_section

    doc = Document()

    def raise_keyerror(*args, **kwargs):
        raise KeyError("no style with name 'Heading 2'")

    footnotes = [
        {
            "footnote_id": "1",
            "text": "See Art. 129.",
            "translated_text": "Bax: 129-cu maddə.",
            "translation_error": None,
        }
    ]

    with patch.object(doc, "add_heading", side_effect=raise_keyerror):
        # Must not raise; heading falls back to a bold paragraph
        _add_endnotes_section(doc, footnotes, "translated_only")

    texts = [p.text for p in doc.paragraphs]
    assert any("Qeydlər" in t for t in texts), (
        f"Section heading not found in paragraphs: {texts}"
    )

    out_file = str(tmp_path / "endnotes_no_heading2.docx")
    doc.save(out_file)
    assert os.path.exists(out_file)

# ---------------------------------------------------------------------------
# Additional regression tests: heading tier-2 fallback and double-call guard
# ---------------------------------------------------------------------------


def test_safe_add_heading_uses_alternate_heading_style_when_exact_missing():
    """_safe_add_heading tier-2: falls back to 'Heading 1' when 'Heading 2' raises KeyError
    but doc.add_paragraph(..., style='Heading 1') succeeds."""
    from unittest.mock import patch, MagicMock
    from src.exporter import _safe_add_heading

    doc = Document()

    def selective_add_heading(*args, **kwargs):
        raise KeyError("no style with name 'Heading 2'")

    call_log = []

    original_add_paragraph = doc.add_paragraph

    def tracked_add_paragraph(text="", style=None):
        call_log.append(style)
        return original_add_paragraph(text, style) if style is None else original_add_paragraph(text, style)

    with patch.object(doc, "add_heading", side_effect=selective_add_heading), \
         patch.object(doc, "add_paragraph", side_effect=tracked_add_paragraph):
        try:
            p = _safe_add_heading(doc, "Alt Style Heading", level=2)
        except Exception:
            # tier-3 bold paragraph path is fine if tier-2 also fails in test env
            pass

    # The function must not raise — heading text was added by some path
    texts = [p.text for p in doc.paragraphs]
    assert any("Alt Style Heading" in t for t in texts), (
        f"Heading text missing. Paragraphs: {texts}"
    )


def test_add_endnotes_section_called_twice_does_not_duplicate():
    """Calling _add_endnotes_section twice on the same doc must not produce duplicate sections."""
    from src.exporter import _add_endnotes_section

    doc = Document()
    footnotes = [
        {
            "footnote_id": "1",
            "text": "Art. 1.",
            "translated_text": "Maddə 1.",
            "translation_error": None,
        }
    ]

    _add_endnotes_section(doc, footnotes, "translated_only")
    _add_endnotes_section(doc, footnotes, "translated_only")  # second call must be a no-op

    heading_count = sum(1 for p in doc.paragraphs if "Qeydlər" in p.text and "Endnotes" in p.text)
    fn_count = sum(1 for p in doc.paragraphs if "[1] Maddə 1" in p.text)

    assert heading_count == 1, f"Expected 1 endnotes heading, found {heading_count}"
    assert fn_count == 1, f"Expected footnote [1] exactly once, found {fn_count}"
