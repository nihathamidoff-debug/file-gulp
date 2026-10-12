import pytest
from src.chunker import chunk_document, split_long_text


@pytest.fixture
def sample_document():
    """Synthetic document with multiple pages, paragraphs, and metadata."""
    return {
        "success": True,
        "error": None,
        "source_format": "pdf",
        "source_file": "academic_sample.pdf",
        "page_count": 2,
        "paragraph_count": 4,
        "pages": [
            {
                "page_number": 1,
                "paragraphs": [
                    {
                        "paragraph_id": 1,
                        "text": "Introduction: Constitutional basis of administrative law.",
                        "source_page": 1,
                        "content_type": "paragraph",
                        "footnotes": [],
                    },
                    {
                        "paragraph_id": 2,
                        "text": "Section 1: Judicial review mechanisms in civil jurisdictions.",
                        "source_page": 1,
                        "content_type": "paragraph",
                        "footnotes": [{"footnote_id": "1", "text": "See Art. 129 Constitution."}],
                    },
                ],
            },
            {
                "page_number": 2,
                "paragraphs": [
                    {
                        "paragraph_id": 3,
                        "text": "Statute Header | Scope of Review",
                        "source_page": 2,
                        "content_type": "table_row",
                        "footnotes": [],
                    },
                    {
                        "paragraph_id": 4,
                        "text": "Conclusion: Synthesizing statutory interpretations.",
                        "source_page": 2,
                        "content_type": "paragraph",
                        "footnotes": [],
                    },
                ],
            },
        ],
    }


def test_chunking_normal_document_ordering(sample_document):
    """Verify normal paragraphs are chunked in document order with stable IDs."""
    result = chunk_document(sample_document, max_chars=1000)

    assert result["success"] is True
    assert result["source_file"] == "academic_sample.pdf"
    assert result["source_format"] == "pdf"
    assert result["chunk_count"] >= 1

    chunks = result["chunks"]
    # Check stable sequential IDs
    assert [c["chunk_id"] for c in chunks] == list(range(1, len(chunks) + 1))

    # All paragraph text is present in order
    all_chunk_text = "\n\n".join(c["text"] for c in chunks)
    assert "Constitutional basis" in all_chunk_text
    assert "Judicial review" in all_chunk_text
    assert "Statute Header | Scope of Review" in all_chunk_text
    assert "Synthesizing statutory interpretations" in all_chunk_text


def test_chunk_size_limits_prefer_paragraph_boundaries():
    """Verify chunker combines whole paragraphs up to max_chars without unnecessary splitting."""
    doc = {
        "success": True,
        "error": None,
        "source_format": "pdf",
        "source_file": "boundary_test.pdf",
        "page_count": 1,
        "paragraph_count": 4,
        "pages": [
            {
                "page_number": 1,
                "paragraphs": [
                    {"paragraph_id": 1, "text": "Paragraph one is short.", "content_type": "paragraph"},
                    {"paragraph_id": 2, "text": "Paragraph two is short.", "content_type": "paragraph"},
                    {"paragraph_id": 3, "text": "Paragraph three is short.", "content_type": "paragraph"},
                    {"paragraph_id": 4, "text": "Paragraph four is short.", "content_type": "paragraph"},
                ],
            }
        ],
    }
    # Each paragraph is ~23-25 chars. Two paragraphs with separator are ~48 chars.
    # With max_chars=60:
    # Chunk 1: Para 1 + Para 2 (~48 chars <= 60)
    # Chunk 2: Para 3 + Para 4 (~50 chars <= 60)
    result = chunk_document(doc, max_chars=60)
    assert result["success"] is True
    assert result["chunk_count"] == 2
    assert result["chunks"][0]["paragraph_ids"] == [1, 2]
    assert result["chunks"][0]["is_partial_paragraph"] is False
    assert result["chunks"][1]["paragraph_ids"] == [3, 4]
    assert result["chunks"][1]["is_partial_paragraph"] is False


def test_long_paragraph_splitting_and_exact_preservation():
    """Verify long paragraph is split into valid segments without losing any words."""
    sentence1 = "Maddə 1. Qanunun məqsədi və hüquqi əsasları."
    sentence2 = "Bu qanun mülki hüquq münasibətlərini tənzimləyir."
    sentence3 = "Tərəflərin bərabərliyi və müqavilə azadlığı təmin edilir."
    long_para = f"{sentence1} {sentence2} {sentence3}"

    doc = {
        "success": True,
        "error": None,
        "source_format": "docx",
        "source_file": "long.docx",
        "page_count": None,
        "paragraph_count": 1,
        "pages": [
            {
                "page_number": None,
                "paragraphs": [
                    {
                        "paragraph_id": 1,
                        "text": long_para,
                        "source_page": None,
                        "content_type": "paragraph",
                        "footnotes": [],
                    }
                ],
            }
        ],
    }

    # Set max_chars small enough to force sentence-boundary splitting
    result = chunk_document(doc, max_chars=60)
    assert result["success"] is True
    assert result["chunk_count"] == 3

    for c in result["chunks"]:
        assert c["character_count"] <= 60
        assert c["is_partial_paragraph"] is True
        assert c["paragraph_ids"] == [1]

    # Verify 100% word preservation
    combined = " ".join(c["text"] for c in result["chunks"])
    assert set(long_para.split()) == set(combined.split())


def test_split_long_text_character_edge_cases():
    """Verify split_long_text handles oversized unbroken strings without crashing."""
    giant_word = "A" * 150
    segments = split_long_text(giant_word, max_chars=50)
    assert len(segments) == 3
    assert all(len(s) <= 50 for s in segments)
    assert "".join(segments) == giant_word


def test_overlap_context_prefix():
    """Verify overlap setting populates context_prefix without duplicating text."""
    doc = {
        "success": True,
        "error": None,
        "source_format": "pdf",
        "source_file": "test.pdf",
        "page_count": 1,
        "paragraph_count": 2,
        "pages": [
            {
                "page_number": 1,
                "paragraphs": [
                    {"paragraph_id": 1, "text": "Paragraph A content.", "content_type": "paragraph", "source_page": 1},
                    {"paragraph_id": 2, "text": "Paragraph B content.", "content_type": "paragraph", "source_page": 1},
                ],
            }
        ],
    }

    result = chunk_document(doc, max_chars=30, overlap_chars=10)
    assert result["success"] is True
    assert result["chunk_count"] == 2

    c1 = result["chunks"][0]
    c2 = result["chunks"][1]

    assert c1["context_prefix"] == ""
    assert c2["context_prefix"] == "A content."  # exactly the last 10 characters of chunk 1 ("Paragraph A content.")
    assert c2["text"] == "Paragraph B content."   # primary text payload is NOT duplicated


def test_tables_and_footnotes_preserved_in_chunks(sample_document):
    """Verify table row content_type and footnote associations are retained."""
    result = chunk_document(sample_document, max_chars=2000)
    assert result["success"] is True
    assert result["chunk_count"] == 1

    chunk = result["chunks"][0]
    assert "table_row" in chunk["content_types"]
    assert "paragraph" in chunk["content_types"]
    assert len(chunk["footnotes"]) == 1
    assert chunk["footnotes"][0]["footnote_id"] == "1"
    assert "See Art. 129 Constitution." in chunk["footnotes"][0]["text"]


def test_empty_document_handling():
    """Verify empty document produces zero chunks cleanly."""
    empty_doc = {
        "success": True,
        "error": None,
        "source_format": "pdf",
        "source_file": "empty.pdf",
        "page_count": 0,
        "paragraph_count": 0,
        "pages": [],
    }

    result = chunk_document(empty_doc)
    assert result["success"] is True
    assert result["chunk_count"] == 0
    assert result["total_characters"] == 0
    assert result["chunks"] == []


def test_failed_ingestion_handling():
    """Verify failed ingestion input returns error dictionary."""
    failed_doc = {
        "success": False,
        "error": "Corrupt file format",
        "source_format": "pdf",
        "source_file": "bad.pdf",
    }

    result = chunk_document(failed_doc)
    assert result["success"] is False
    assert "Corrupt file format" in result["error"]
    assert result["chunk_count"] == 0
    assert result["chunks"] == []


@pytest.mark.parametrize("invalid_input", [None, "invalid string", 123, []])
def test_invalid_input_type(invalid_input):
    """Verify non-dict inputs are rejected cleanly."""
    result = chunk_document(invalid_input)
    assert result["success"] is False
    assert "Invalid document input" in result["error"]
