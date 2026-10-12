"""Unit tests for the Streamlit web application pipeline (streamlit_app.py).

All tests use mocked translation to guarantee zero live Gemini API calls and
zero API quota consumption during testing.
"""

import io
import os
from unittest.mock import MagicMock, patch
import pytest
from docx import Document

from streamlit_app import (
    process_document_pipeline,
    estimate_document_chunks,
    format_expected_time,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_docx_bytes():
    """Read binary bytes from samples/sample.docx."""
    path = os.path.join("samples", "sample.docx")
    assert os.path.exists(path), f"Missing {path}"
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture
def sample_pdf_bytes():
    """Read binary bytes from samples/sample.pdf."""
    path = os.path.join("samples", "sample.pdf")
    assert os.path.exists(path), f"Missing {path}"
    with open(path, "rb") as f:
        return f.read()


def _mock_translate_chunks_success(chunked_doc, **kwargs):
    """Mock translator that returns successful Azerbaijani translations."""
    result = dict(chunked_doc)
    translated_chunks = []
    for c in chunked_doc.get("chunks", []):
        c_copy = dict(c)
        c_copy["translated_text"] = f"[Azərbaycan]: {c_copy['text']}"
        c_copy["status"] = "success"
        c_copy["translation_error"] = None
        c_copy["translated_footnotes"] = [
            {
                "footnote_id": fn.get("footnote_id", "1"),
                "text": fn.get("text", ""),
                "translated_text": f"[Azərbaycan qeyd]: {fn.get('text', '')}",
            }
            for fn in c_copy.get("footnotes", [])
        ]
        translated_chunks.append(c_copy)

    result["chunks"] = translated_chunks
    result["translated_chunk_count"] = len(translated_chunks)
    result["failed_chunk_count"] = 0
    return result


# ---------------------------------------------------------------------------
# Pipeline Validation Tests
# ---------------------------------------------------------------------------


def test_process_empty_file_bytes():
    """Empty file bytes should return error immediately."""
    res = process_document_pipeline(b"", "empty.docx")
    assert res["success"] is False
    assert "boşdur" in res["error"] or "empty" in res["error"].lower()


def test_process_unsupported_format():
    """Unsupported extension like .txt should return clear error."""
    res = process_document_pipeline(b"Sample text content", "sample.txt")
    assert res["success"] is False
    assert "Dəstəklənməyən" in res["error"] or "unsupported" in res["error"].lower()


def test_process_corrupt_docx_bytes():
    """Corrupt bytes with docx extension should fail gracefully during ingestion."""
    res = process_document_pipeline(b"Not a zip file docx bytes", "corrupted.docx")
    assert res["success"] is False
    assert "Sənəd oxunmadı" in res["error"] or "xəta" in res["error"].lower()


# ---------------------------------------------------------------------------
# End-to-End Mocked Pipeline Tests (DOCX & PDF)
# ---------------------------------------------------------------------------


def test_process_docx_pipeline_translated_only(sample_docx_bytes):
    """Full pipeline run on DOCX bytes with translated_only mode."""
    with patch("streamlit_app.translate_chunks", side_effect=_mock_translate_chunks_success):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
            export_mode="translated_only",
        )

    assert res["success"] is True
    assert res["error"] is None
    assert res["docx_bytes"] is not None
    assert len(res["docx_bytes"]) > 0
    assert res["output_filename"] == "sample_az_translated_only.docx"

    # Validate generated DOCX structure using python-docx
    doc_io = io.BytesIO(res["docx_bytes"])
    doc = Document(doc_io)
    paragraphs_text = [p.text for p in doc.paragraphs if p.text.strip()]
    assert len(paragraphs_text) > 0
    assert any("[Azərbaycan]:" in p for p in paragraphs_text)


def test_process_docx_pipeline_side_by_side(sample_docx_bytes):
    """Full pipeline run on DOCX bytes with side_by_side mode."""
    with patch("streamlit_app.translate_chunks", side_effect=_mock_translate_chunks_success):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
            export_mode="side_by_side",
        )

    assert res["success"] is True
    assert res["output_filename"] == "sample_az_side_by_side.docx"

    doc_io = io.BytesIO(res["docx_bytes"])
    doc = Document(doc_io)
    paragraphs_text = [p.text for p in doc.paragraphs if p.text.strip()]
    assert any("[Orijinal / Original]:" in p for p in paragraphs_text)
    assert any("[Azərbaycan / Azerbaijani]:" in p for p in paragraphs_text)


def test_process_pdf_pipeline_mocked(sample_pdf_bytes):
    """Full pipeline run on PDF bytes."""
    with patch("streamlit_app.translate_chunks", side_effect=_mock_translate_chunks_success):
        res = process_document_pipeline(
            file_bytes=sample_pdf_bytes,
            filename="sample.pdf",
            api_key="mock-key",
            export_mode="translated_only",
        )

    assert res["success"] is True
    assert res["docx_bytes"] is not None
    assert len(res["docx_bytes"]) > 0
    assert res["output_filename"] == "sample_az_translated_only.docx"

    doc_io = io.BytesIO(res["docx_bytes"])
    doc = Document(doc_io)
    paragraphs_text = [p.text for p in doc.paragraphs if p.text.strip()]
    assert len(paragraphs_text) > 0


def test_process_pipeline_handles_translation_error(sample_docx_bytes):
    """Pipeline gracefully captures and reports translation failures."""
    def _mock_translate_fail(*args, **kwargs):
        return {
            "success": False,
            "error": "GEMINI_API_KEY is not set or invalid",
            "chunks": [],
        }

    with patch("streamlit_app.translate_chunks", side_effect=_mock_translate_fail):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key=None,
        )

    assert res["success"] is False
    assert "Tərcümə xətası" in res["error"]
    assert "GEMINI_API_KEY" in res["error"]


def test_estimate_document_chunks(sample_docx_bytes, sample_pdf_bytes):
    """estimate_document_chunks returns integer chunk count for valid docx/pdf, None for invalid."""
    docx_chunks = estimate_document_chunks(sample_docx_bytes, "sample.docx")
    assert isinstance(docx_chunks, int)
    assert docx_chunks > 0

    pdf_chunks = estimate_document_chunks(sample_pdf_bytes, "sample.pdf")
    assert isinstance(pdf_chunks, int)
    assert pdf_chunks > 0

    assert estimate_document_chunks(b"", "empty.docx") is None
    assert estimate_document_chunks(b"some text", "sample.txt") is None


def test_format_expected_time():
    """format_expected_time returns clear, human-readable Azerbaijani time estimates."""
    assert "10 saniyə" in format_expected_time(0)
    # 1 chunk at 5 RPM (12s/chunk) -> ~12 saniyə (1 hissə)
    one_chunk = format_expected_time(1, rpm=5)
    assert "12 saniyə" in one_chunk
    assert "(1 hissə)" in one_chunk

    # 6 chunks at 5 RPM (72s total) -> ~1 dəq 12 san (6 hissə)
    six_chunks = format_expected_time(6, rpm=5)
    assert "1 dəq 12 san" in six_chunks
    assert "(6 hissə)" in six_chunks


def test_process_pipeline_handles_translation_timeout(sample_docx_bytes):
    """Pipeline catches TranslationTimeoutError and returns polite Azerbaijani user message."""
    from src.translator import TranslationTimeoutError

    with patch("streamlit_app.translate_chunks", side_effect=TranslationTimeoutError("Job timeout")):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
        )

    assert res["success"] is False
    assert "Sorğu vaxtı bitdi" in res["error"]
    assert "daha kiçik fayl" in res["error"]


def test_process_pipeline_handles_rate_limit_exceeded(sample_docx_bytes):
    """Pipeline catches TranslationRateLimitExceeded and returns polite Azerbaijani message."""
    from src.translator import TranslationRateLimitExceeded

    with patch("streamlit_app.translate_chunks", side_effect=TranslationRateLimitExceeded("All models rate limited")):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
        )

    assert res["success"] is False
    assert "məşğuldur" in res["error"] or "sorğu limiti" in res["error"]


def test_process_pipeline_handles_connection_dropped(sample_docx_bytes):
    """Pipeline catches ConnectionDroppedError and returns network drop advice in Azerbaijani."""
    from src.translator import ConnectionDroppedError

    with patch("streamlit_app.translate_chunks", side_effect=ConnectionDroppedError("WinError 10054")):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
        )

    assert res["success"] is False
    assert "Şəbəkə bağlantısı" in res["error"]


def test_process_pipeline_passes_progress_callback(sample_docx_bytes):
    """Pipeline correctly wires progress_callback to translate_chunks."""
    callback_events = []

    def mock_progress(cur, tot, msg):
        callback_events.append((cur, tot, msg))

    def fake_translate(chunked_doc, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb(1, 2, "Processing 1")
            cb(2, 2, "Processing 2")
        return _mock_translate_chunks_success(chunked_doc, **kwargs)

    with patch("streamlit_app.translate_chunks", side_effect=fake_translate):
        res = process_document_pipeline(
            file_bytes=sample_docx_bytes,
            filename="sample.docx",
            api_key="mock-key",
            progress_callback=mock_progress,
        )

    assert res["success"] is True
    assert len(callback_events) == 2
    assert callback_events[0][0] == 1
    assert callback_events[1][0] == 2


