"""Focused tests for DOCX formatting preservation via in-place translation."""

import os
import xml.etree.ElementTree as ET
import pytest
import docx
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from src.document_ingestion import ingest_document
from src.chunker import chunk_document
from src.exporter import export_to_docx
from src.docx_formatter import export_docx_with_formatting, translate_docx_inplace


def _add_horizontal_rule_to_paragraph(para):
    """Add a bottom border to paragraph to create a horizontal rule in Word."""
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "12")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "4F81BD")
    pBdr.append(bottom)
    pPr.append(pBdr)


def _create_synthetic_styled_docx(filepath: str) -> str:
    """Create a synthetic DOCX file with rich formatting properties."""
    doc = Document()

    # 1. Heading 1
    h1 = doc.add_heading("Introduction to Civil Law", level=1)

    # 2. Paragraph with 12pt font, mixed bold/regular runs, and custom spacing
    p1 = doc.add_paragraph()
    p1.paragraph_format.space_before = Pt(14)
    p1.paragraph_format.space_after = Pt(7)
    p1.paragraph_format.line_spacing = 1.25

    run1 = p1.add_run("Article 1. ")
    run1.bold = True
    run1.font.name = "Times New Roman"
    run1.font.size = Pt(12)

    run2 = p1.add_run("The general principles of contracts and obligations.")
    run2.bold = False
    run2.font.name = "Times New Roman"
    run2.font.size = Pt(12)

    # 3. Empty paragraph with horizontal rule (bottom border)
    p_hr = doc.add_paragraph()
    _add_horizontal_rule_to_paragraph(p_hr)

    # 4. Paragraph with italic run and 10pt font
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_before = Pt(6)
    p2.paragraph_format.space_after = Pt(10)

    run3 = p2.add_run("Important Note: ")
    run3.italic = True
    run3.font.name = "Arial"
    run3.font.size = Pt(10)

    run4 = p2.add_run("All rights are reserved under statutory law.")
    run4.font.name = "Arial"
    run4.font.size = Pt(10)

    # 5. Table (2x2) with custom cell content
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].paragraphs[0].text = "Term"
    table.rows[0].cells[0].paragraphs[0].runs[0].bold = True
    table.rows[0].cells[1].paragraphs[0].text = "Definition"
    table.rows[0].cells[1].paragraphs[0].runs[0].bold = True

    table.rows[1].cells[0].paragraphs[0].text = "Obligation"
    table.rows[1].cells[1].paragraphs[0].text = "A legal bond between parties."

    # 6. Final paragraph
    p3 = doc.add_paragraph("Concluding academic commentary on civil procedure.")

    doc.save(filepath)
    return filepath


def test_docx_formatting_preserved_in_translated_only(tmp_path):
    """Verify in-place translation preserves font sizes, spacing, headings, tables, and HR."""
    source_path = str(tmp_path / "source.docx")
    out_path = str(tmp_path / "translated_only.docx")
    _create_synthetic_styled_docx(source_path)

    # Ingest and chunk
    ingested = ingest_document(source_path)
    assert ingested["success"] is True

    chunked = chunk_document(ingested, max_chars=3000, overlap_chars=0)
    assert chunked["success"] is True

    # Build translated mock result
    translated = dict(chunked)
    for c in translated["chunks"]:
        text = c["text"]
        # Simple simulated translation
        t_text = text.replace("Introduction to Civil Law", "Mülki Hüquqa Giriş")
        t_text = t_text.replace("Article 1.", "Maddə 1.")
        t_text = t_text.replace(
            "The general principles of contracts and obligations.",
            "Müqavilələrin və öhdəliklərin ümumi prinsipləri."
        )
        t_text = t_text.replace("Important Note:", "Mühüm Qeyd:")
        t_text = t_text.replace(
            "All rights are reserved under statutory law.",
            "Bütün hüquqlar qanunvericiliklə qorunur."
        )
        t_text = t_text.replace("Term | Definition", "Termin | Tərif")
        t_text = t_text.replace(
            "Obligation | A legal bond between parties.",
            "Öhdəlik | Tərəflər arasında hüquqi əlaqə."
        )
        t_text = t_text.replace(
            "Concluding academic commentary on civil procedure.",
            "Mülki mühakimə icraatı üzrə yekun akademik şərh."
        )
        c["translated_text"] = t_text
        c["status"] = "success"

    # Export using formatting preservation
    result_path = export_to_docx(
        translated,
        out_path,
        mode="translated_only",
        original_docx_path=source_path,
    )
    assert os.path.exists(result_path)

    # Load exported document and inspect preserved formatting
    exported_doc = Document(out_path)

    # 1. Heading check
    h = exported_doc.paragraphs[0]
    assert "Mülki Hüquqa Giriş" in h.text
    assert h.style.name.startswith("Heading")

    # 2. Paragraph 1 font and spacing check
    p1 = exported_doc.paragraphs[1]
    assert "Maddə 1." in p1.text
    assert "Müqavilələrin və öhdəliklərin ümumi prinsipləri." in p1.text
    assert p1.paragraph_format.space_before.pt == 14
    assert p1.paragraph_format.space_after.pt == 7
    assert round(float(p1.paragraph_format.line_spacing), 2) == 1.25

    # Run-level formatting preservation (12pt font preserved!)
    assert len(p1.runs) >= 1
    # Check that font size is 12pt (NOT 11pt default)
    assert any(r.font.size and r.font.size.pt == 12 for r in p1.runs)
    # Check bold label preserved
    assert any(r.bold and "Maddə 1." in r.text for r in p1.runs)

    # 3. Horizontal rule check (paragraph 2 has bottom border)
    p_hr = exported_doc.paragraphs[2]
    pPr = p_hr._p.find(qn("w:pPr"))
    assert pPr is not None
    pBdr = pPr.find(qn("w:pBdr"))
    assert pBdr is not None
    bottom = pBdr.find(qn("w:bottom"))
    assert bottom is not None
    assert bottom.get(qn("w:val")) == "single"

    # 4. Paragraph 3 font and spacing check (10pt Arial)
    p2 = exported_doc.paragraphs[3]
    assert "Mühüm Qeyd:" in p2.text
    assert p2.paragraph_format.space_after.pt == 10
    assert any(r.font.size and r.font.size.pt == 10 for r in p2.runs)
    assert any(r.italic and "Mühüm Qeyd:" in r.text for r in p2.runs)

    # 5. Table translation and layout check
    table = exported_doc.tables[0]
    assert len(table.rows) == 2
    assert len(table.columns) == 2
    assert "Termin" in table.rows[0].cells[0].text
    assert "Tərif" in table.rows[0].cells[1].text
    assert "Öhdəlik" in table.rows[1].cells[0].text
    assert "Tərəflər arasında hüquqi əlaqə." in table.rows[1].cells[1].text


def test_docx_formatting_preserved_in_side_by_side(tmp_path):
    """Verify side_by_side mode creates labeled alternating blocks with preserved structure."""
    source_path = str(tmp_path / "source_sbs.docx")
    out_path = str(tmp_path / "side_by_side.docx")
    _create_synthetic_styled_docx(source_path)

    ingested = ingest_document(source_path)
    chunked = chunk_document(ingested, max_chars=3000, overlap_chars=0)

    translated = dict(chunked)
    for c in translated["chunks"]:
        c["translated_text"] = f"[Azərbaycan]: {c['text']}"
        c["status"] = "success"

    result_path = export_to_docx(
        translated,
        out_path,
        mode="side_by_side",
        original_docx_path=source_path,
    )
    assert os.path.exists(result_path)

    exported_doc = Document(out_path)
    paras_text = [p.text for p in exported_doc.paragraphs if p.text.strip()]

    # Verify alternating labels are present
    assert any("[Orijinal / Original]:" in p for p in paras_text)
    assert any("[Azərbaycan / Azerbaijani]:" in p for p in paras_text)

    # Verify both original and translated text appear
    assert any("Introduction to Civil Law" in p for p in paras_text)
    assert any("[Azərbaycan]: Introduction to Civil Law" in p for p in paras_text)


def test_docx_formatting_raises_on_missing_original_docx(tmp_path):
    """Constraint 5: Do not silently fall back to plain-text rebuilding if original DOCX is missing."""
    out_path = str(tmp_path / "output.docx")
    dummy_result = {
        "success": True,
        "error": None,
        "chunks": [{"chunk_id": 1, "text": "hello", "translated_text": "salam", "status": "success"}],
    }

    with pytest.raises(ValueError, match="not found"):
        export_to_docx(
            dummy_result,
            out_path,
            original_docx_path="c:\\nonexistent_file_path_12345.docx",
        )


def test_docx_inplace_mapping_no_drift_with_empty_spacing_paragraphs():
    """Verify empty paragraphs and spacing lines do not cause off-by-one mapping drift."""
    doc = Document()
    p1 = doc.add_paragraph("First paragraph text")
    doc.add_paragraph("")  # empty spacing paragraph
    doc.add_paragraph("   ")  # whitespace paragraph
    p2 = doc.add_paragraph("Second paragraph text")
    doc.add_paragraph("")  # empty spacing
    p3 = doc.add_paragraph("Third paragraph text")

    # Ingestion assigns:
    # paragraph_id 1 -> "First paragraph text"
    # paragraph_id 2 -> "Second paragraph text"
    # paragraph_id 3 -> "Third paragraph text"
    translation_map = {
        1: "Birinci abzas mətni",
        2: "İkinci abzas mətni",
        3: "Üçüncü abzas mətni",
    }

    translate_docx_inplace(doc, translation_map)

    # Non-empty paragraphs must have exact matching translations without drift
    assert doc.paragraphs[0].text == "Birinci abzas mətni"
    assert doc.paragraphs[1].text == ""
    assert doc.paragraphs[2].text == "   "
    assert doc.paragraphs[3].text == "İkinci abzas mətni"
    assert doc.paragraphs[4].text == ""
    assert doc.paragraphs[5].text == "Üçüncü abzas mətni"

