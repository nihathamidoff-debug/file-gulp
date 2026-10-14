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


def test_translate_chunks_accepts_batch_footnotes_argument(footnote_chunk_doc, monkeypatch):
    """Regression test: verify translate_chunks accepts batch_footnotes keyword argument."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "Tərcümə edilmiş mətn\n\n---QEYD---\n[QEYD 1]: Tərcümə qeyd 1\n\n---QEYD---\n[QEYD 2]: Tərcümə qeyd 2"
    mock_client.models.generate_content.return_value = mock_resp

    with patch.object(translator, "_get_client", return_value=mock_client):
        # Must not raise TypeError: unexpected keyword argument 'batch_footnotes'
        result = translator.translate_chunks(footnote_chunk_doc, batch_footnotes=True)

    assert result["success"] is True
    chunk = result["chunks"][0]
    assert chunk["status"] == "success"
    assert len(chunk["translated_footnotes"]) == 2
    assert chunk["translated_footnotes"][0]["translated_text"] == "Tərcümə qeyd 1"
    assert chunk["translated_footnotes"][1]["translated_text"] == "Tərcümə qeyd 2"
    assert result["api_usage"]["footnotes_batched"] is True


def test_fallback_from_quota_exhausted_to_next_eligible_model(single_chunk_doc, monkeypatch):
    """When a model hits quota/rate limits, it transitions to the next eligible model in FALLBACK_MODELS."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    attempted_models = []

    def fake_generate(model, contents, config=None):
        attempted_models.append(model)
        if model in ("gemini-3.8-flash", "gemini-3.7-flash"):
            raise Exception("429 ResourceExhausted: Quota limit reached for model")
        r = MagicMock()
        r.text = "Tərcümə uğurlu oldu."
        r.usage_metadata = MagicMock(prompt_token_count=100, candidates_token_count=50, total_token_count=150)
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(
            single_chunk_doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"],
        )

    assert result["success"] is True
    assert result["chunks"][0]["status"] == "success"
    assert result["chunks"][0]["translated_text"] == "Tərcümə uğurlu oldu."
    assert result["chunks"][0]["model_used"] == "gemini-3.6-flash"
    assert "gemini-3.8-flash" in attempted_models
    assert "gemini-3.7-flash" in attempted_models
    assert "gemini-3.6-flash" in attempted_models
    assert result["api_usage"]["fallback_occurred"] is True
    assert len(result["api_usage"]["fallback_events"]) == 2


def test_per_model_request_limits_transitions_to_next_model(monkeypatch):
    """Internal limit of max_requests_per_model transitions to next model once reached."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc = {
        "success": True, "error": None, "source_file": "test.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 3, "total_characters": 60,
        "chunks": [
            _make_chunk(1, "Text one"),
            _make_chunk(2, "Text two"),
            _make_chunk(3, "Text three"),
        ],
    }

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        r = MagicMock()
        r.text = f"Tərcümə: {model}"
        r.usage_metadata = MagicMock(prompt_token_count=50, candidates_token_count=20, total_token_count=70)
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        # Limit to 2 requests per model
        result = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            max_requests_per_model=2,
        )

    assert result["success"] is True
    # Chunks 1 & 2 should use gemini-3.8-flash (2 requests), chunk 3 should transition to gemini-3.7-flash
    assert models_called == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
    assert result["chunks"][0]["model_used"] == "gemini-3.8-flash"
    assert result["chunks"][1]["model_used"] == "gemini-3.8-flash"
    assert result["chunks"][2]["model_used"] == "gemini-3.7-flash"
    assert result["api_usage"]["requests_per_model"]["gemini-3.8-flash"] == 2
    assert result["api_usage"]["requests_per_model"]["gemini-3.7-flash"] == 1


def test_successful_chunks_not_repeated_during_fallback(monkeypatch):
    """If chunk 1 succeeds on model A, and chunk 2 triggers fallback to model B, chunk 1 is not repeated."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc = {
        "success": True, "error": None, "source_file": "test.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 2, "total_characters": 40,
        "chunks": [
            _make_chunk(1, "Chunk 1 text"),
            _make_chunk(2, "Chunk 2 text"),
        ],
    }

    calls = []

    def fake_generate(model, contents, config=None):
        calls.append((model, contents))
        if "Chunk 1 text" in contents:
            r = MagicMock()
            r.text = "Tərcümə 1"
            return r
        elif "Chunk 2 text" in contents:
            if model == "gemini-3.8-flash":
                raise Exception("429 Resource exhausted")
            r = MagicMock()
            r.text = "Tərcümə 2"
            return r
        raise RuntimeError("Unexpected contents")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
        )

    assert result["success"] is True
    # Chunk 1 must be translated exactly once
    chunk1_calls = [c for c in calls if "Chunk 1 text" in c[1]]
    assert len(chunk1_calls) == 1
    assert chunk1_calls[0][0] == "gemini-3.8-flash"
    assert result["chunks"][0]["translated_text"] == "Tərcümə 1"
    assert result["chunks"][1]["translated_text"] == "Tərcümə 2"


def test_all_models_exhausted_preserves_completed_chunks_and_raises_clear_error(monkeypatch):
    """When all models are exhausted, TranslationRateLimitExceeded preserves completed translations."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    doc = {
        "success": True, "error": None, "source_file": "test.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 2, "total_characters": 40,
        "chunks": [
            _make_chunk(1, "Successful chunk"),
            _make_chunk(2, "Failed chunk"),
        ],
    }

    def fake_generate(model, contents, config=None):
        if "Successful chunk" in contents:
            r = MagicMock()
            r.text = "Uğurla tərcümə edilmiş hissə"
            return r
        # Chunk 2 fails across all models with 429
        raise Exception("429 ResourceExhausted: Project quota exhausted")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        with pytest.raises(translator.TranslationRateLimitExceeded) as exc_info:
            translator.translate_chunks(
                doc,
                model="gemini-3.8-flash",
                fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            )

    exc = exc_info.value
    # Check that partial_result is preserved on the exception
    assert exc.partial_result is not None
    partial = exc.partial_result
    assert partial["chunks"][0]["status"] == "success"
    assert partial["chunks"][0]["translated_text"] == "Uğurla tərcümə edilmiş hissə"
    assert partial["chunks"][1]["status"] == "failed"
    assert partial["translated_chunk_count"] == 1
    assert partial["failed_chunk_count"] == 1


def test_auth_error_not_treated_as_quota_exhaustion(monkeypatch):
    """Authentication / invalid API key error raises immediately without attempting fallback models."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "bad-key")

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        raise Exception("401 API_KEY_INVALID: User API key not valid")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with pytest.raises(Exception, match="API_KEY_INVALID"):
        translator._call_api(mock_client, "gemini-3.8-flash", "system", "text")

    # Must NOT have fallen back to other models
    assert models_called == ["gemini-3.8-flash"]


def test_model_unavailable_404_transitions_safely(single_chunk_doc, monkeypatch):
    """HTTP 404 / unsupported model marks model unavailable and transitions to next model."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        if model == "gemini-3.8-flash":
            raise Exception("404 Not Found: models/gemini-3.8-flash is not found for API version")
        r = MagicMock()
        r.text = "Tərcümə tamamlandı."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(
            single_chunk_doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-2.5-flash"],
        )

    assert result["success"] is True
    assert result["chunks"][0]["model_used"] == "gemini-2.5-flash"
    assert models_called == ["gemini-3.8-flash", "gemini-2.5-flash"]
    assert result["api_usage"]["model_status"]["gemini-3.8-flash"] == "unavailable"


def test_per_model_request_and_token_accounting(single_chunk_doc, monkeypatch):
    """Usage summary correctly records requests_per_model, tokens_per_model, and final_models_by_chunk."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    def fake_generate(model, contents, config=None):
        r = MagicMock()
        r.text = "Azərbaycan mətni"
        r.usage_metadata = MagicMock(prompt_token_count=120, candidates_token_count=60, total_token_count=180)
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(single_chunk_doc, model="gemini-3.8-flash")

    usage = result["api_usage"]
    assert usage["total_api_calls"] == 1
    assert usage["requests_per_model"]["gemini-3.8-flash"] == 1
    assert usage["tokens_per_model"]["gemini-3.8-flash"]["prompt_tokens"] == 120
    assert usage["tokens_per_model"]["gemini-3.8-flash"]["candidates_tokens"] == 60
    assert usage["tokens_per_model"]["gemini-3.8-flash"]["total_tokens"] == 180
    assert usage["final_models_by_chunk"][1] == "gemini-3.8-flash"


def test_terminology_memory_and_instructions_included_in_prompt(monkeypatch):
    """Terminology instructions and matched terms from memory/glossary are included in API prompt."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    # Document text containing a recognized legal term (Schuldverhältnis)
    doc = {
        "success": True, "error": None, "source_file": "legal.docx",
        "source_format": "docx", "max_chars": 1500, "overlap_chars": 0,
        "chunk_count": 1, "total_characters": 50,
        "chunks": [
            _make_chunk(1, "Das Schuldverhältnis entsteht durch Vertrag."),
        ],
    }

    captured_prompt = []

    def fake_generate(model, contents, config=None):
        captured_prompt.append(contents)
        r = MagicMock()
        r.text = "Borc münasibəti müqavilə ilə yaranır."
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    custom_glossary = {"vertrag": "müqavilə"}

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc, glossary=custom_glossary)

    assert result["success"] is True
    assert len(captured_prompt) == 1
    prompt_sent = captured_prompt[0]
    # Matched terms should be in the prompt sent to API
    assert "schuldverhältnis" in prompt_sent.lower()
    assert "borc münasibəti" in prompt_sent.lower()
    assert "vertrag" in prompt_sent.lower()
    assert "müqavilə" in prompt_sent.lower()
    # Check that system prompt has terminology hierarchy instructions
    assert "Terminologiya iyerarxiyası" in translator._SYSTEM_PROMPT
    assert "Məna ifadədən əvvəl gəlir" in translator._SYSTEM_PROMPT


def test_translation_prompt_preserves_structural_and_footnote_markers():
    """System prompt enforces strict structural preservation, table columns, and footnote markers."""
    from src import translator

    prompt = translator._SYSTEM_PROMPT
    assert "Cədvəl sütun ayırıcısı ( | ) saxlanılsın" in prompt
    assert "YALNIZ tərcümə mətnini qaytarın" in prompt
    assert "Giriş, şərh, tərcüməçi qeydi, Markdown blokları (```) və ya keyfiyyət hesabatı ƏLAVƏ ETMƏYİN" in prompt
    assert translator._FOOTNOTE_BATCH_SEPARATOR == "\n\n---QEYD---\n"


def test_gemma_model_prompt_adaptation_without_system_instruction(single_chunk_doc, monkeypatch):
    """Gemma models embed system prompt into contents without passing system_instruction in config."""
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    captured_config = []
    captured_contents = []

    def fake_generate(model, contents, config=None):
        captured_config.append(config)
        captured_contents.append(contents)
        r = MagicMock()
        r.text = "Gemma tərcüməsi"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(single_chunk_doc, model="gemma-4-31b-it")

    assert result["success"] is True
    assert len(captured_config) == 1
    # Gemma config must NOT have system_instruction set
    assert getattr(captured_config[0], "system_instruction", None) is None
    # System prompt should be prepended into contents
    assert "Sən akademik və hüquqi sənədlər üzrə" in captured_contents[0]
    assert "---" in captured_contents[0]
    assert single_chunk_doc["chunks"][0]["text"] in captured_contents[0]


# ---------------------------------------------------------------------------
# Fallback, Circuit Breaker, Retries, and Long-Document Reliability Tests
# ---------------------------------------------------------------------------


def test_unlimited_and_positive_request_limits(monkeypatch):
    """max_requests_per_model=0 means unlimited; positive value caps actual API attempts."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    # 1. Test positive limit: max 2 requests per model
    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 3, "total_characters": 90,
        "chunks": [
            _make_chunk(1, "Chunk 1"),
            _make_chunk(2, "Chunk 2"),
            _make_chunk(3, "Chunk 3"),
        ],
    }

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        r = MagicMock()
        r.text = f"Tərcümə: {model}"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        res = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            max_requests_per_model=2,
        )

    assert res["success"] is True
    # Chunks 1 and 2 used gemini-3.8-flash (2 attempts), Chunk 3 used gemini-3.7-flash
    assert models_called == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
    assert res["api_usage"]["requests_per_model"]["gemini-3.8-flash"] == 2
    assert res["api_usage"]["requests_per_model"]["gemini-3.7-flash"] == 1
    assert "gemini-3.8-flash" in res["api_usage"]["models_skipped"]
    assert "limit_reached" in res["api_usage"]["models_skipped"]["gemini-3.8-flash"]

    # 2. Test unlimited limit: max_requests_per_model=0
    models_called.clear()
    with patch.object(translator, "_get_client", return_value=mock_client):
        res_unlimited = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            max_requests_per_model=0,
        )

    assert res_unlimited["success"] is True
    # All 3 chunks should use gemini-3.8-flash
    assert models_called == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.8-flash"]
    assert res_unlimited["api_usage"]["requests_per_model"]["gemini-3.8-flash"] == 3


def test_distinct_request_counters_and_cache_hits_excluded(monkeypatch):
    """Counters accurately track successful, failed, retries, and total attempts. Cache hits do not increment attempts."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    # Document with identical text in chunk 1 and chunk 2
    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 2, "total_characters": 60,
        "chunks": [
            _make_chunk(1, "Eyni mətn"),
            _make_chunk(2, "Eyni mətn"),
        ],
    }

    call_count = 0

    def fake_generate(model, contents, config=None):
        nonlocal call_count
        call_count += 1
        r = MagicMock()
        r.text = "Tərcümə"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(doc, model="gemini-3.8-flash")

    assert result["success"] is True
    assert call_count == 1  # Only 1 actual API call!
    usage = result["api_usage"]
    assert usage["total_api_calls"] == 1
    assert usage["total_successful_requests"] == 1
    assert usage["total_failed_attempts"] == 0
    assert usage["total_retries"] == 0
    assert usage["cache_hits"] == 1
    assert usage["per_model_stats"]["gemini-3.8-flash"]["successful_requests"] == 1
    assert usage["per_model_stats"]["gemini-3.8-flash"]["failed_attempts"] == 0
    assert usage["per_model_stats"]["gemini-3.8-flash"]["total_attempts"] == 1


def test_circuit_breaker_trips_on_consecutive_transient_failures(monkeypatch):
    """Model trips circuit breaker after 2 consecutive transient failures and is skipped on subsequent chunks."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 2, "total_characters": 60,
        "chunks": [
            _make_chunk(1, "Parça 1"),
            _make_chunk(2, "Parça 2"),
        ],
    }

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        # Primary model gemini-3.8-flash fails with 503 Service Unavailable
        if model == "gemini-3.8-flash":
            raise Exception("503 Service Unavailable: Server overloaded")
        r = MagicMock()
        r.text = f"Uğurlu tərcümə: {model}"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        result = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
        )

    assert result["success"] is True
    # On Chunk 1:
    # Attempt 1 on 3.8 fails (503), Retry 1 (attempt 2) on 3.8 fails (503) -> 2 consecutive failures -> circuit breaker TRIPS!
    # Falls back to 3.7 which succeeds for Chunk 1.
    # On Chunk 2:
    # 3.8 is circuit broken, so get_eligible_models() SKIPS 3.8 completely! Directly calls 3.7.
    assert models_called == [
        "gemini-3.8-flash",  # Chunk 1 attempt 1
        "gemini-3.8-flash",  # Chunk 1 retry 1 (breaker trips!)
        "gemini-3.7-flash",  # Chunk 1 fallback
        "gemini-3.7-flash",  # Chunk 2 (3.8 skipped!)
    ]

    usage = result["api_usage"]
    assert usage["model_status"]["gemini-3.8-flash"] == "circuit_broken"
    assert "circuit_broken" in usage["models_skipped"]["gemini-3.8-flash"]
    assert usage["per_model_stats"]["gemini-3.8-flash"]["failed_attempts"] == 2
    assert usage["per_model_stats"]["gemini-3.8-flash"]["retries"] == 1
    assert usage["per_model_stats"]["gemini-3.7-flash"]["successful_requests"] == 2


def test_circuit_breaker_resets_on_success(monkeypatch):
    """A success resets consecutive transient failures counter to 0."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    manager = translator.ModelFallbackManager(primary_model="gemini-3.8-flash")
    # 1 failure
    manager.record_failure("gemini-3.8-flash", "SERVICE_UNAVAILABLE", "503 overloaded")
    assert manager.consecutive_transient_failures["gemini-3.8-flash"] == 1
    assert manager.model_status["gemini-3.8-flash"] == "active"

    # Success resets to 0
    manager.record_success("gemini-3.8-flash", {"prompt_tokens": 10, "candidates_tokens": 20})
    assert manager.consecutive_transient_failures["gemini-3.8-flash"] == 0
    assert manager.model_status["gemini-3.8-flash"] == "active"


def test_immediate_fallback_on_429_and_404_without_retrying_same_model(monkeypatch):
    """429 (quota) and 404 (unavailable) fall back to next model immediately without retries."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    # 1. Test 429
    calls_429 = []

    def fake_generate_429(model, contents, config=None):
        calls_429.append(model)
        if model == "gemini-3.8-flash":
            raise Exception("429 ResourceExhausted: Quota exceeded for model")
        r = MagicMock()
        r.text = "Success on 3.7"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_429

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 1, "total_characters": 30,
        "chunks": [_make_chunk(1, "Test text")],
    }

    with patch.object(translator, "_get_client", return_value=mock_client):
        res_429 = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
        )

    assert res_429["success"] is True
    # gemini-3.8-flash called exactly ONCE (no retry on 429)
    assert calls_429 == ["gemini-3.8-flash", "gemini-3.7-flash"]
    assert res_429["api_usage"]["model_status"]["gemini-3.8-flash"] == "quota_exhausted"

    # 2. Test 404
    calls_404 = []

    def fake_generate_404(model, contents, config=None):
        calls_404.append(model)
        if model == "gemini-3.8-flash":
            raise Exception("404 Not Found: Model is not found for API version")
        r = MagicMock()
        r.text = "Success on 3.7"
        return r

    mock_client.models.generate_content.side_effect = fake_generate_404

    with patch.object(translator, "_get_client", return_value=mock_client):
        res_404 = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
        )

    assert res_404["success"] is True
    # gemini-3.8-flash called exactly ONCE (no retry on 404)
    assert calls_404 == ["gemini-3.8-flash", "gemini-3.7-flash"]
    assert res_404["api_usage"]["model_status"]["gemini-3.8-flash"] == "unavailable"


def test_immediate_abort_on_auth_errors(monkeypatch):
    """401/403 auth errors abort immediately without cycling through fallback models or chunks."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "bad-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 2, "total_characters": 60,
        "chunks": [
            _make_chunk(1, "Chunk 1"),
            _make_chunk(2, "Chunk 2"),
        ],
    }

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        raise Exception("401 Unauthorized: Invalid API Key provided.")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        with pytest.raises(Exception, match="401 Unauthorized") as exc_info:
            translator.translate_chunks(
                doc,
                model="gemini-3.8-flash",
                fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            )

    # Exactly 1 call was made to the first model; no cycling to gemini-3.7-flash or chunk 2!
    assert models_called == ["gemini-3.8-flash"]
    # exc has partial_result attached
    partial = getattr(exc_info.value, "partial_result", None)
    assert partial is not None
    assert partial["success"] is False
    assert 1 in partial["failed_chunk_ids"]


def test_retry_after_extraction_and_jitter_delays():
    """Verify Retry-After parsing and retry delays."""
    from src import translator

    # 1. Extract retry-after from string
    exc = Exception("Rate limit exceeded. Retry-after: 2.5 seconds")
    assert translator._extract_retry_after(exc) == 2.5

    # 2. Extract from response header mock
    class HeaderMock(Exception):
        pass
    mock_exc = HeaderMock("Service unavailable")
    mock_exc.headers = {"retry-after": "4.2"}
    assert translator._extract_retry_after(mock_exc) == 4.2

    # 3. Respect max cap on retry-after
    delay = translator._calculate_retry_delay(1, exc=mock_exc, max_retry_after=3.0)
    assert delay == 3.0

    # 4. Standard jitter delays
    delay_1 = translator._calculate_retry_delay(1, exc=Exception("generic error"))
    assert 1.0 <= delay_1 <= 2.0
    delay_2 = translator._calculate_retry_delay(2, exc=Exception("generic error"))
    assert 3.0 <= delay_2 <= 4.0


def test_protect_completed_chunks_and_accurate_reporting(monkeypatch):
    """Completed chunks are preserved, failed_chunk_ids are reported, and success is False on partial failure."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 1500, "overlap_chars": 0, "chunk_count": 3, "total_characters": 90,
        "chunks": [
            _make_chunk(1, "Maddə 1"),
            _make_chunk(2, "Maddə 2"),
            _make_chunk(3, "Maddə 3"),
        ],
    }

    def fake_generate(model, contents, config=None):
        if "Maddə 2" in contents:
            # Chunk 2 fails on all models with rate limit
            raise Exception("429 ResourceExhausted: Quota limit reached")
        r = MagicMock()
        r.text = f"Tərcümə: {contents[:10]}"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        # When all models fail on chunk 2, TranslationRateLimitExceeded is raised with partial_result
        with pytest.raises(translator.TranslationRateLimitExceeded) as exc_info:
            translator.translate_chunks(
                doc,
                model="gemini-3.8-flash",
                fallback_models=["gemini-3.8-flash"],
            )

    partial = exc_info.value.partial_result
    assert partial is not None
    assert partial["success"] is False
    assert partial["translated_chunk_count"] == 1
    assert partial["failed_chunk_count"] == 1
    assert partial["failed_chunk_ids"] == [2]
    # Chunk 1 translation was preserved!
    assert partial["chunks"][0]["status"] == "success"
    assert "Tərcümə" in partial["chunks"][0]["translated_text"]
    # Chunk 2 is failed
    assert partial["chunks"][1]["status"] == "failed"


def test_default_request_limit_is_seven(monkeypatch):
    """ModelFallbackManager defaults to 7 requests per model when no override is given."""
    import importlib
    from src import translator as tr

    # Ensure env var not set so we exercise the hard-coded default
    monkeypatch.delenv("GEMINI_MAX_REQUESTS_PER_MODEL", raising=False)
    manager = tr.ModelFallbackManager(primary_model="gemini-3.8-flash")
    assert manager.max_requests_per_model == 7


def test_seven_attempt_limit_is_enforced(monkeypatch):
    """When max_requests_per_model=7, the 8th chunk falls back to the next model."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    chunks = [_make_chunk(i, f"Chunk {i}") for i in range(1, 10)]  # 9 chunks
    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 3000, "overlap_chars": 0, "chunk_count": 9, "total_characters": 270,
        "chunks": chunks,
    }

    models_called = []

    def fake_generate(model, contents, config=None):
        models_called.append(model)
        r = MagicMock()
        r.text = f"Translated by {model}"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        res = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
            max_requests_per_model=7,
        )

    assert res["success"] is True
    primary_calls = models_called.count("gemini-3.8-flash")
    fallback_calls = models_called.count("gemini-3.7-flash")
    assert primary_calls == 7, f"Expected 7 primary calls, got {primary_calls}"
    assert fallback_calls == 2, f"Expected 2 fallback calls, got {fallback_calls}"
    assert res["api_usage"]["requests_per_model"]["gemini-3.8-flash"] == 7
    assert res["api_usage"]["requests_per_model"]["gemini-3.7-flash"] == 2
    assert "gemini-3.8-flash" in res["api_usage"]["models_skipped"]


def test_503_uses_bounded_retries_then_falls_back(monkeypatch):
    """On 503 errors, the model retries up to MAX_RETRIES-1 times then falls back, not immediately."""
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    sleep_calls = []
    monkeypatch.setattr(time, "sleep", lambda d: sleep_calls.append(d))

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 3000, "overlap_chars": 0, "chunk_count": 1, "total_characters": 30,
        "chunks": [_make_chunk(1, "Test text")],
    }

    call_order = []

    def fake_generate(model, contents, config=None):
        call_order.append(model)
        if model == "gemini-3.8-flash":
            raise Exception("503 Service Unavailable: The model is temporarily overloaded")
        r = MagicMock()
        r.text = "Success"
        return r

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        res = translator.translate_chunks(
            doc,
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
        )

    assert res["success"] is True
    # Circuit breaker trips after 2 consecutive transient failures, so primary is called exactly 2 times
    primary_calls = call_order.count("gemini-3.8-flash")
    CIRCUIT_BREAKER_THRESHOLD = 2
    assert primary_calls == CIRCUIT_BREAKER_THRESHOLD, (
        f"Expected {CIRCUIT_BREAKER_THRESHOLD} calls on primary before circuit break, got {primary_calls}"
    )
    assert "gemini-3.7-flash" in call_order
    # 1 sleep between the 2 primary attempts (before the 2nd retry)
    assert len(sleep_calls) >= 1
    # Circuit breaker tripped after 2 consecutive failures
    assert res["api_usage"]["model_status"]["gemini-3.8-flash"] == "circuit_broken"


# ---------------------------------------------------------------------------
# Regression: 503 on ALL models — must raise with partial results, not loop
# ---------------------------------------------------------------------------


def test_all_models_503_raises_with_partial_results(monkeypatch):
    """When every fallback model also returns 503, the circuit breaker trips and
    TranslationTimeoutError is raised with partial_result preserving any
    chunks that were translated before the outage.

    This verifies the pipeline does not loop forever on a full service outage.
    """
    import time
    from src import translator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(time, "sleep", lambda _: None)

    doc = {
        "success": True, "error": None, "source_file": "doc.docx", "source_format": "docx",
        "max_chars": 3000, "overlap_chars": 0, "chunk_count": 3, "total_characters": 90,
        "chunks": [
            _make_chunk(1, "First chunk"),
            _make_chunk(2, "Second chunk"),
            _make_chunk(3, "Third chunk"),
        ],
    }

    call_count = {"n": 0}

    def fake_generate(model, contents, config=None):
        call_count["n"] += 1
        # Chunk 1 succeeds on first call; everything else gets 503
        if call_count["n"] == 1 and "First chunk" in contents:
            r = MagicMock()
            r.text = "Birinci hissə"
            return r
        raise Exception("503 Service Unavailable: The model is temporarily overloaded")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate

    with patch.object(translator, "_get_client", return_value=mock_client):
        # All models 503 → TranslationTimeoutError (attached with partial_result before re-raise)
        with pytest.raises(translator.TranslationTimeoutError) as exc_info:
            translator.translate_chunks(
                doc,
                model="gemini-3.8-flash",
                fallback_models=["gemini-3.8-flash", "gemini-3.7-flash"],
                max_requests_per_model=4,
            )

    exc = exc_info.value
    partial = getattr(exc, "partial_result", None)
    assert partial is not None, "partial_result must be attached to the exception"

    # Chunk 1 was completed before the outage — must be preserved
    assert partial["chunks"][0]["status"] == "success"
    assert partial["chunks"][0]["translated_text"] == "Birinci hissə"

    # Chunk 2 is the one that failed (all models circuit-broken on it)
    assert partial["chunks"][1]["status"] == "failed"

    # Chunk 3 was never attempted — it may not have a 'status' key at all
    # (the exception was raised before the loop reached it)
    chunk3_status = partial["chunks"][2].get("status", "not_attempted")
    assert chunk3_status in ("failed", "not_attempted"), (
        f"Unexpected status for un-attempted chunk 3: {chunk3_status!r}"
    )

    # API must have stopped well before looping over all chunks * models indefinitely
    assert call_count["n"] <= 12, (
        f"Too many API calls: {call_count['n']} — possible infinite retry loop"
    )

