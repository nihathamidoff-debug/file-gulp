"""Tests for src/translator.py — all API calls are mocked (no live requests)."""

import copy
import pytest
from unittest.mock import MagicMock, patch, call


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_chunk(chunk_id, text, footnotes=None, context_prefix="", content_types=None):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "character_count": len(text),
        "paragraph_ids": [chunk_id],
        "source_pages": [1],
        "content_types": content_types or ["paragraph"],
        "footnotes": footnotes or [],
        "is_partial_paragraph": False,
        "context_prefix": context_prefix,
    }


@pytest.fixture
def single_chunk_doc():
    return {
        "success": True,
        "error": None,
        "source_file": "test.pdf",
        "source_format": "pdf",
        "max_chars": 1500,
        "overlap_chars": 0,
        "chunk_count": 1,
        "total_characters": 50,
        "chunks": [
            _make_chunk(1, "Introduction: Constitutional basis of administrative law.")
        ],
    }


@pytest.fixture
def multi_chunk_doc():
    return {
        "success": True,
        "error": None,
        "source_file": "test.docx",
        "source_format": "docx",
        "max_chars": 1500,
        "overlap_chars": 20,
        "chunk_count": 3,
        "total_characters": 120,
        "chunks": [
            _make_chunk(1, "Maddə 1. Qanunun məqsədi.", context_prefix=""),
            _make_chunk(
                2,
                "Maddə 2. Əsas anlayışlar.",
                footnotes=[{"footnote_id": "1", "text": "See Art. 129 Constitution."}],
                context_prefix="nunun məqsədi.",
            ),
            _make_chunk(3, "Maddə 3. Tətbiq sahəsi.", context_prefix="s anlayışlar."),
        ],
    }


@pytest.fixture
def footnote_chunk_doc():
    return {
        "success": True,
        "error": None,
        "source_file": "footnotes.docx",
        "source_format": "docx",
        "max_chars": 1500,
        "overlap_chars": 0,
        "chunk_count": 1,
        "total_characters": 60,
        "chunks": [
            _make_chunk(
                1,
                "Section 2. Legal obligations of contracting parties.",
                footnotes=[
                    {"footnote_id": "1", "text": "See Civil Code Art. 406."},
                    {"footnote_id": "2", "text": "Cf. Supreme Court ruling 2020-123."},
                ],
            )
        ],
    }


# ---------------------------------------------------------------------------
# Helper: build a mock client whose generate_content returns a given text
# ---------------------------------------------------------------------------


def _mock_client(return_text="TRANSLATED"):
    mock_response = MagicMock()
    mock_response.text = return_text
    client = MagicMock()
    client.models.generate_content.return_value = mock_response
    return client


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------


def test_translate_rejects_non_dict():
    from src.translator import translate_chunks
    result = translate_chunks("not a dict")
    assert result["success"] is False
    assert "expected dict" in result["error"]


def test_translate_rejects_failed_chunked_doc():
    from src.translator import translate_chunks
    bad_doc = {"success": False, "error": "Chunking failed", "chunks": []}
    result = translate_chunks(bad_doc)
    assert result["success"] is False
    assert "failed" in result["error"].lower()


def test_translate_raises_on_missing_api_key(single_chunk_doc, monkeypatch):
    """translate_chunks should return error dict when API key is absent."""
    from src.translator import translate_chunks
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = translate_chunks(single_chunk_doc)
    assert result["success"] is False
    assert "GEMINI_API_KEY" in result["error"]


# ---------------------------------------------------------------------------
# Core translation tests (mocked client)
# ---------------------------------------------------------------------------


def test_translate_single_chunk_success(single_chunk_doc, monkeypatch):
    """Single chunk: translated_text populated, status=success."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Maddə 1. İnzibati hüququn konstitusiya əsası.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(single_chunk_doc)

    assert result["success"] is True
    chunk = result["chunks"][0]
    assert chunk["status"] == "success"
    assert chunk["translated_text"] == "Maddə 1. İnzibati hüququn konstitusiya əsası."
    assert chunk["translation_error"] is None
    assert result["translated_chunk_count"] == 1
    assert result["failed_chunk_count"] == 0


def test_translate_preserves_chunk_order_and_ids(multi_chunk_doc, monkeypatch):
    """Chunk IDs and order must be preserved after translation."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Tərcümə edilmiş mətn.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(multi_chunk_doc)

    chunks = result["chunks"]
    assert [c["chunk_id"] for c in chunks] == [1, 2, 3]
    for c in chunks:
        assert c["status"] == "success"
        assert "paragraph_ids" in c
        assert "source_pages" in c
        assert "content_types" in c


def test_translated_text_does_not_contain_context_prefix(multi_chunk_doc, monkeypatch):
    """context_prefix must be used only as model context, never duplicated in translated_text."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    call_texts = []

    def fake_generate(model, contents, config=None):
        call_texts.append(contents)
        mock_response = MagicMock()
        mock_response.text = "Tərcümə."
        return mock_response

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(multi_chunk_doc)

    # Translated text must not start with any context_prefix content
    for chunk in result["chunks"]:
        assert chunk["translated_text"] == "Tərcümə."
        # The context_prefix should not appear inside translated_text
        prefix = chunk.get("context_prefix", "")
        if prefix:
            assert prefix not in chunk["translated_text"]


def test_translate_footnotes_separately(footnote_chunk_doc, monkeypatch):
    """Each footnote is translated individually and re-attached to chunk."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    responses = iter([
        "Bölmə 2. Müqavilə tərəflərinin hüquqi öhdəlikləri.",  # body
        "Mülki Məcəllənin 406-cı maddəsinə baxın.",             # footnote 1
        "2020-123 saylı Ali Məhkəmə qərarına müq.",             # footnote 2
    ])

    def fake_generate(model, contents, config=None):
        r = MagicMock()
        r.text = next(responses)
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(footnote_chunk_doc)

    chunk = result["chunks"][0]
    assert chunk["status"] == "success"
    assert len(chunk["translated_footnotes"]) == 2
    assert chunk["translated_footnotes"][0]["footnote_id"] == "1"
    assert chunk["translated_footnotes"][0]["translated_text"] == "Mülki Məcəllənin 406-cı maddəsinə baxın."
    assert chunk["translated_footnotes"][1]["footnote_id"] == "2"


def test_translate_footnotes_deduplication(monkeypatch):
    """If the same footnote_id appears twice in a chunk, translate it only once."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc = {
        "success": True, "error": None, "source_file": "dup.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 1, "total_characters": 30,
        "chunks": [
            _make_chunk(
                1, "Some text.",
                footnotes=[
                    {"footnote_id": "1", "text": "Note A."},
                    {"footnote_id": "1", "text": "Note A."},  # duplicate
                ],
            )
        ],
    }

    call_count = 0

    def fake_generate(model, contents, config=None):
        nonlocal call_count
        call_count += 1
        r = MagicMock()
        r.text = "Translated."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc)

    # body call (1) + unique footnote call (1) = 2 total, not 3
    assert call_count == 2
    assert len(result["chunks"][0]["translated_footnotes"]) == 1


def test_translate_empty_chunk_skipped(monkeypatch):
    """Chunks with empty text are skipped without calling the API."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc = {
        "success": True, "error": None, "source_file": "empty.pdf",
        "source_format": "pdf", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 1, "total_characters": 0,
        "chunks": [_make_chunk(1, "   ")],
    }

    mock_client = _mock_client("Should not be called.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc)

    chunk = result["chunks"][0]
    assert chunk["status"] == "skipped"
    assert chunk["translated_text"] == ""
    mock_client.models.generate_content.assert_not_called()


def test_translate_marks_failed_chunk_on_api_error(single_chunk_doc, monkeypatch):
    """On non-retryable API error, chunk is marked failed and remaining chunks continue."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc_two_chunks = {
        **single_chunk_doc,
        "chunk_count": 2,
        "chunks": [
            _make_chunk(1, "First paragraph."),
            _make_chunk(2, "Second paragraph."),
        ],
    }

    call_no = 0

    def fake_generate(model, contents, config=None):
        nonlocal call_no
        call_no += 1
        if call_no == 1:
            # Use a non-retryable error (no "429"/"rate"/"quota"/"5xx"/"timeout")
            raise Exception("invalid_argument: Bad request")
        r = MagicMock()
        r.text = "İkinci abzas."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc_two_chunks)

    chunks = result["chunks"]
    assert chunks[0]["status"] == "failed"
    assert "invalid_argument" in chunks[0]["translation_error"]
    assert chunks[0]["translated_footnotes"] == []  # safe default

    assert chunks[1]["status"] == "success"
    assert chunks[1]["translated_text"] == "İkinci abzas."

    assert result["failed_chunk_count"] == 1
    assert result["translated_chunk_count"] == 1


def test_retry_failed_only_skips_successful_chunks(monkeypatch):
    """retry_failed_only=True must not re-translate chunks that already succeeded."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    # Build a 3-chunk document where chunk 2 has NO footnotes (simple retry case)
    doc = {
        "success": True, "error": None, "source_file": "retry.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 3, "total_characters": 60,
        "chunks": [
            {**_make_chunk(1, "First para."), "status": "success",
             "translated_text": "Əvvəlcədən tərcümə edilmiş.",
             "translated_footnotes": []},
            {**_make_chunk(2, "Second para."), "status": "failed",
             "translated_text": "", "translation_error": "Timeout",
             "translated_footnotes": []},
            {**_make_chunk(3, "Third para."), "status": "success",
             "translated_text": "Əvvəlcədən tərcümə edilmiş 3.",
             "translated_footnotes": []},
        ],
    }

    mock_client = _mock_client("Yenidən tərcümə.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc, retry_failed_only=True)

    # chunk 2 has no footnotes → exactly 1 API call (body only)
    assert mock_client.models.generate_content.call_count == 1

    chunks = result["chunks"]
    assert chunks[0]["translated_text"] == "Əvvəlcədən tərcümə edilmiş."
    assert chunks[1]["translated_text"] == "Yenidən tərcümə."
    assert chunks[1]["status"] == "success"
    assert chunks[2]["translated_text"] == "Əvvəlcədən tərcümə edilmiş 3."


def test_translate_without_footnotes_flag(footnote_chunk_doc, monkeypatch):
    """translate_footnotes=False must skip footnote API calls."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Translated body.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(
            footnote_chunk_doc, translate_footnotes=False
        )

    # Only one API call (body), no footnote calls
    assert mock_client.models.generate_content.call_count == 1
    chunk = result["chunks"][0]
    # translated_footnotes present but translated_text is None (not translated)
    for fn in chunk["translated_footnotes"]:
        assert fn["translated_text"] is None


def test_original_input_not_mutated(multi_chunk_doc, monkeypatch):
    """translate_chunks must not modify the caller's input dict."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("X")
    original_text = multi_chunk_doc["chunks"][0]["text"]

    with patch.object(translator, "_get_client", return_value=mock_client):
        translator.translate_chunks(multi_chunk_doc)

    assert multi_chunk_doc["chunks"][0]["text"] == original_text
    assert "translated_text" not in multi_chunk_doc["chunks"][0]


def test_translated_chunk_preserves_source_metadata(single_chunk_doc, monkeypatch):
    """Ensure source metadata (paragraph_ids, source_pages, etc.) is preserved."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Translated.")

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(single_chunk_doc)

    chunk = result["chunks"][0]
    assert chunk["paragraph_ids"] == [1]
    assert chunk["source_pages"] == [1]
    assert chunk["content_types"] == ["paragraph"]
    assert chunk["is_partial_paragraph"] is False


def test_translate_counts_correct(multi_chunk_doc, monkeypatch):
    """translated_chunk_count and failed_chunk_count must be accurate."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    call_no = 0

    def fake_generate(model, contents, config=None):
        nonlocal call_no
        call_no += 1
        if call_no == 2:  # fail chunk 2's body with a non-retryable error
            raise RuntimeError("permission denied: unauthorized")
        r = MagicMock()
        r.text = "Ok."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(multi_chunk_doc)

    assert result["translated_chunk_count"] == 2
    assert result["failed_chunk_count"] == 1


def test_translate_fallback_across_models_on_limit(single_chunk_doc, monkeypatch):
    """When gemini-3.8-flash hits rate limit, automatically falls back to gemini-3.7-flash."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    models_attempted = []

    def fake_generate(model, contents, config=None):
        models_attempted.append(model)
        if "3.8" in model:
            raise Exception("429 Resource exhausted: Rate limit reached")
        r = MagicMock()
        r.text = "Tərcümə edildi (3.7 modeli ilə)."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(single_chunk_doc, model="gemini-3.8-flash")

    assert result["success"] is True
    chunk = result["chunks"][0]
    assert chunk["status"] == "success"
    assert chunk["translated_text"] == "Tərcümə edildi (3.7 modeli ilə)."
    assert any("3.8" in m for m in models_attempted)
    assert any("3.7" in m for m in models_attempted)


def test_translate_raises_rate_limit_exceeded_when_all_models_fail(monkeypatch):
    """When all cascade models hit rate limits, _call_api raises TranslationRateLimitExceeded."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = Exception("429 ResourceExhausted: Quota limit reached")

    with pytest.raises(translator.TranslationRateLimitExceeded, match="RATE_LIMIT_EXCEEDED"):
        translator._call_api(mock_client, "gemini-3.8-flash", "system", "text")


def test_translate_connection_dropped_winerror_10054(monkeypatch):
    """Network connection drops (WinError 10054 / reset) raise ConnectionDroppedError."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = ConnectionResetError("[WinError 10054] An existing connection was forcibly closed by the remote host")

    with pytest.raises(translator.ConnectionDroppedError, match="CONNECTION_DROPPED"):
        translator._call_api(mock_client, "gemini-3.8-flash", "system", "text")


def test_translate_timeout_aborts_cleanly(single_chunk_doc, monkeypatch):
    """When translation job exceeds timeout_seconds threshold, TranslationTimeoutError is raised."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Translated text")

    # Pass an already-expired timeout threshold (-1 second)
    with patch.object(translator, "_get_client", return_value=mock_client):
        with pytest.raises(translator.TranslationTimeoutError, match="timed out"):
            translator.translate_chunks(single_chunk_doc, timeout_seconds=-1)


def test_translate_progress_callback_invoked(multi_chunk_doc, monkeypatch):
    """Progress callback receives chunk progress updates during translation."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = _mock_client("Tərcümə")

    progress_events = []

    def callback(current, total, msg):
        progress_events.append((current, total, msg))

    with patch.object(translator, "_get_client", return_value=mock_client):
        translator.translate_chunks(multi_chunk_doc, progress_callback=callback)

    assert len(progress_events) == 3
    assert progress_events[0][0] == 1
    assert progress_events[-1][0] == 3
    assert progress_events[0][1] == 3
