import os
import subprocess
import sys
import docx
import fitz
import pytest

from src.document_ingestion import ingest_document
from src.docx_parser import extract_text_from_docx


@pytest.fixture
def sample_docx(tmp_path):
    """Generate a clean synthetic DOCX file with multiple paragraphs and empty lines."""
    docx_path = str(tmp_path / "sample.docx")
    doc = docx.Document()
    doc.add_paragraph("First paragraph: Administrative law fundamentals.")
    doc.add_paragraph("")  # empty paragraph
    doc.add_paragraph("   ")  # whitespace paragraph
    doc.add_paragraph("Second paragraph: Judicial review and statutory interpretation.")
    doc.add_paragraph("Third paragraph: Conclusions and institutional implications.")
    doc.save(docx_path)
    return docx_path


@pytest.fixture
def azerbaijani_docx(tmp_path):
    """Generate a synthetic DOCX with Azerbaijani legal text and special characters."""
    docx_path = str(tmp_path / "azerbaijani_sample.docx")
    doc = docx.Document()
    doc.add_paragraph("Maddə 1. Qanunun məqsədi və hüquqi əsasları.")
    doc.add_paragraph("Maddə 2. Əsas anlayışlar və təriflər.")
    doc.add_paragraph("ə, Ə, ı, İ, ö, Ö, ü, Ü, ş, Ş, ç, Ç, ğ, Ğ")
    doc.save(docx_path)
    return docx_path


@pytest.fixture
def corrupt_docx(tmp_path):
    """Create a corrupt file with .docx extension."""
    bad_path = str(tmp_path / "corrupt.docx")
    with open(bad_path, "wb") as f:
        f.write(b"NOT_A_VALID_ZIP_OR_DOCX_FILE")
    return bad_path


def test_docx_parser_success_and_order(sample_docx):
    """Verify that docx parser extracts paragraphs in order and ignores empty paragraphs."""
    result = extract_text_from_docx(sample_docx)

    assert result["success"] is True
    assert result["error"] is None
    assert result["source_format"] == "docx"
    assert result["paragraph_count"] == 3
    assert result["page_count"] is None
    assert len(result["pages"]) == 1

    paragraphs = result["pages"][0]["paragraphs"]
    assert len(paragraphs) == 3

    # Check paragraph 1
    assert paragraphs[0]["paragraph_id"] == 1
    assert paragraphs[0]["text"] == "First paragraph: Administrative law fundamentals."
    assert paragraphs[0]["source_paragraph"] == 1

    # Check paragraph 2 (was 4th in doc due to empty lines)
    assert paragraphs[1]["paragraph_id"] == 2
    assert paragraphs[1]["text"] == "Second paragraph: Judicial review and statutory interpretation."
    assert paragraphs[1]["source_paragraph"] == 4

    # Check paragraph 3
    assert paragraphs[2]["paragraph_id"] == 3
    assert paragraphs[2]["text"] == "Third paragraph: Conclusions and institutional implications."
    assert paragraphs[2]["source_paragraph"] == 5


def test_docx_azerbaijani_unicode_preservation(azerbaijani_docx):
    """Verify that Azerbaijani Latin characters are preserved exactly in DOCX extraction."""
    result = extract_text_from_docx(azerbaijani_docx)

    assert result["success"] is True
    assert result["paragraph_count"] == 3

    paras = [p["text"] for p in result["pages"][0]["paragraphs"]]
    assert "Maddə 1. Qanunun məqsədi və hüquqi əsasları." in paras
    assert "Maddə 2. Əsas anlayışlar və təriflər." in paras

    # Check all 14 characters
    required_chars = ["ə", "Ə", "ı", "İ", "ö", "Ö", "ü", "Ü", "ş", "Ş", "ç", "Ç", "ğ", "Ğ"]
    all_text = " ".join(paras)
    for ch in required_chars:
        assert ch in all_text, f"Character '{ch}' not preserved in DOCX extraction."


def test_docx_error_handling(corrupt_docx, tmp_path):
    """Verify handling of missing or corrupt DOCX files."""
    missing_path = str(tmp_path / "nonexistent.docx")
    res_missing = extract_text_from_docx(missing_path)
    assert res_missing["success"] is False
    assert "File not found" in res_missing["error"]

    res_corrupt = extract_text_from_docx(corrupt_docx)
    assert res_corrupt["success"] is False
    assert res_corrupt["error"] is not None


def test_ingest_document_routing_pdf(tmp_path):
    """Verify ingest_document routes PDF files to PDF pipeline and conforms to schema."""
    pdf_path = str(tmp_path / "test.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Sample PDF text content for ingestion.")
    doc.save(pdf_path)
    doc.close()

    result = ingest_document(pdf_path)
    assert result["success"] is True
    assert result["source_format"] == "pdf"
    assert result["source_file"] == "test.pdf"
    assert result["page_count"] == 1
    assert result["paragraph_count"] >= 1
    assert len(result["pages"]) == 1
    assert "Sample PDF text content" in result["pages"][0]["paragraphs"][0]["text"]


def test_ingest_document_routing_docx(sample_docx):
    """Verify ingest_document routes DOCX files to DOCX pipeline and conforms to schema."""
    result = ingest_document(sample_docx)
    assert result["success"] is True
    assert result["source_format"] == "docx"
    assert result["source_file"] == os.path.basename(sample_docx)
    assert result["page_count"] is None
    assert result["paragraph_count"] == 3
    assert len(result["pages"]) == 1


def test_ingest_document_unsupported_format(tmp_path):
    """Verify ingest_document rejects unsupported file formats with a descriptive error."""
    unsupported_file = str(tmp_path / "notes.txt")
    with open(unsupported_file, "w", encoding="utf-8") as f:
        f.write("Some notes")

    result = ingest_document(unsupported_file)
    assert result["success"] is False
    assert "Unsupported file format" in result["error"]
    assert result["source_format"] == "unsupported"


def test_common_schema_uniformity(sample_docx, tmp_path):
    """Verify that PDF and DOCX results share the exact same top-level keys."""
    pdf_path = str(tmp_path / "schema_check.pdf")
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((50, 72), "PDF text")
    doc.save(pdf_path)
    doc.close()

    pdf_res = ingest_document(pdf_path)
    docx_res = ingest_document(sample_docx)

    common_keys = {"success", "error", "source_format", "source_file", "page_count", "paragraph_count", "pages"}
    assert common_keys.issubset(set(pdf_res.keys()))
    assert common_keys.issubset(set(docx_res.keys()))

    # Check paragraph entry keys
    pdf_para = pdf_res["pages"][0]["paragraphs"][0]
    docx_para = docx_res["pages"][0]["paragraphs"][0]
    para_keys = {"paragraph_id", "text"}
    assert para_keys.issubset(set(pdf_para.keys()))
    assert para_keys.issubset(set(docx_para.keys()))


def test_cli_execution_with_docx(azerbaijani_docx):
    """Verify app.py CLI accepts and extracts DOCX files."""
    result = subprocess.run(
        [sys.executable, "app.py", azerbaijani_docx],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True
    )
    assert "Academic PDF Translator - Project Foundation Initialized" in result.stdout
    assert "Extracted 3 paragraph(s)" in result.stdout
    assert "Paragraph 1" in result.stdout
    assert "Maddə 1. Qanunun məqsədi və hüquqi əsasları." in result.stdout


def test_docx_table_reading_order_extraction(tmp_path):
    """Verify that table rows are extracted in reading order between paragraphs."""
    docx_path = str(tmp_path / "table_doc.docx")
    doc = docx.Document()
    doc.add_paragraph("Introductory text preceding table.")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Statute Header"
    table.cell(0, 1).text = "Article Header"
    table.cell(1, 0).text = "Civil Code"
    table.cell(1, 1).text = "Article 442"

    doc.add_paragraph("Concluding text following table.")
    doc.save(docx_path)

    result = extract_text_from_docx(docx_path)
    assert result["success"] is True
    assert result["paragraph_count"] == 4

    paras = result["pages"][0]["paragraphs"]
    assert paras[0]["text"] == "Introductory text preceding table."
    assert paras[0]["content_type"] == "paragraph"
    assert paras[0]["paragraph_id"] == 1

    assert paras[1]["text"] == "Statute Header | Article Header"
    assert paras[1]["content_type"] == "table_row"
    assert paras[1]["paragraph_id"] == 2

    assert paras[2]["text"] == "Civil Code | Article 442"
    assert paras[2]["content_type"] == "table_row"
    assert paras[2]["paragraph_id"] == 3

    assert paras[3]["text"] == "Concluding text following table."
    assert paras[3]["content_type"] == "paragraph"
    assert paras[3]["paragraph_id"] == 4


@pytest.fixture
def docx_with_footnotes_and_tables(tmp_path):
    """Generate a self-contained synthetic DOCX with tables and footnotes."""
    import io
    import zipfile
    import xml.etree.ElementTree as ET
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    target_path = str(tmp_path / "academic_sample.docx")
    doc = docx.Document()
    p1 = doc.add_paragraph("First paragraph citing footnote reference.")
    run = p1.add_run()
    fn_ref = OxmlElement("w:footnoteReference")
    fn_ref.set(qn("w:id"), "1")
    run._r.append(fn_ref)

    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Column 1 Header"
    tbl.cell(0, 1).text = "Column 2 Header"
    tbl.cell(1, 0).text = "Civil Code"
    tbl.cell(1, 1).text = "Article 442"

    p2 = doc.add_paragraph("Second paragraph concluding analysis.")

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    fn_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
        '  <w:footnote w:id="1">\n'
        '    <w:p><w:r><w:t>Citation 1: Azerbaijani Civil Code Art. 442.</w:t></w:r></w:p>\n'
        '  </w:footnote>\n'
        '</w:footnotes>'
    ).encode("utf-8")

    out_buf = io.BytesIO()
    with zipfile.ZipFile(buf, "r") as zin, zipfile.ZipFile(out_buf, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/_rels/document.xml.rels":
                root = ET.fromstring(data)
                rel = ET.Element(
                    "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship",
                    {
                        "Id": "rIdFn",
                        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes",
                        "Target": "footnotes.xml",
                    },
                )
                root.append(rel)
                data = ET.tostring(root, encoding="utf-8")
            zout.writestr(item, data)
        zout.writestr("word/footnotes.xml", fn_xml)

    with open(target_path, "wb") as f:
        f.write(out_buf.getvalue())

    return target_path


def test_docx_footnotes_association(docx_with_footnotes_and_tables):
    """Verify footnote extraction and reference association on synthetic document with footnotes."""
    result = extract_text_from_docx(docx_with_footnotes_and_tables)

    assert result["success"] is True
    assert result["footnotes_count"] == 1
    assert len(result["footnotes"]) == 1
    assert result["footnotes"][0]["text"] == "Citation 1: Azerbaijani Civil Code Art. 442."

    # Verify footnote is associated to referencing paragraph
    p1 = result["pages"][0]["paragraphs"][0]
    assert len(p1.get("footnotes", [])) == 1
    assert p1["footnotes"][0]["footnote_id"] == "1"
    assert "Civil Code Art. 442" in p1["footnotes"][0]["text"]

