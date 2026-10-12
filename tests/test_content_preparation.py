import pytest
from src.content_preparation import prepare_extracted_content, split_into_paragraphs


def test_split_into_paragraphs_with_blank_lines():
    """Verify that text with blank lines is split into distinct paragraphs."""
    raw_text = "Paragraph 1 line A\nline B\n\nParagraph 2 line C\n\n\nParagraph 3 line D"
    paragraphs = split_into_paragraphs(raw_text)
    assert len(paragraphs) == 3
    assert paragraphs[0] == "Paragraph 1 line A\nline B"
    assert paragraphs[1] == "Paragraph 2 line C"
    assert paragraphs[2] == "Paragraph 3 line D"


def test_split_into_paragraphs_fallback_no_blank_lines():
    """Verify fallback treats text without blank lines as a single paragraph."""
    raw_text = "Line 1 of continuous text.\nLine 2 of continuous text."
    paragraphs = split_into_paragraphs(raw_text)
    assert len(paragraphs) == 1
    assert paragraphs[0] == "Line 1 of continuous text.\nLine 2 of continuous text."


def test_prepare_valid_multipage_content():
    """Test valid multi-page parsing result preparation."""
    parser_result = {
        "success": True,
        "error": None,
        "page_count": 2,
        "pages": [
            {
                "page_number": 1,
                "text": "Intro paragraph 1.\n\nIntro paragraph 2.",
                "has_text": True,
            },
            {
                "page_number": 2,
                "text": "Chapter 1 discussion.",
                "has_text": True,
            },
        ],
    }

    result = prepare_extracted_content(parser_result)

    assert result["success"] is True
    assert result["error"] is None
    assert result["page_count"] == 2
    assert result["paragraph_count"] == 3

    # Check page 1
    page1 = result["pages"][0]
    assert page1["page_number"] == 1
    assert len(page1["paragraphs"]) == 2
    assert page1["paragraphs"][0]["paragraph_id"] == 1
    assert page1["paragraphs"][0]["source_page"] == 1
    assert page1["paragraphs"][0]["text"] == "Intro paragraph 1."
    assert page1["paragraphs"][1]["paragraph_id"] == 2
    assert page1["paragraphs"][1]["source_page"] == 1
    assert page1["paragraphs"][1]["text"] == "Intro paragraph 2."

    # Check page 2
    page2 = result["pages"][1]
    assert page2["page_number"] == 2
    assert len(page2["paragraphs"]) == 1
    assert page2["paragraphs"][0]["paragraph_id"] == 3
    assert page2["paragraphs"][0]["source_page"] == 2
    assert page2["paragraphs"][0]["text"] == "Chapter 1 discussion."


def test_preservation_of_page_and_paragraph_order():
    """Verify that page order and paragraph order are strictly preserved."""
    parser_result = {
        "success": True,
        "error": None,
        "page_count": 3,
        "pages": [
            {"page_number": 1, "text": "Alpha\n\nBeta", "has_text": True},
            {"page_number": 2, "text": "Gamma\n\nDelta", "has_text": True},
            {"page_number": 3, "text": "Epsilon", "has_text": True},
        ],
    }

    result = prepare_extracted_content(parser_result)
    assert [p["page_number"] for p in result["pages"]] == [1, 2, 3]

    all_paras = [p["text"] for page in result["pages"] for p in page["paragraphs"]]
    assert all_paras == ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]

    all_ids = [p["paragraph_id"] for page in result["pages"] for p in page["paragraphs"]]
    assert all_ids == [1, 2, 3, 4, 5]


def test_empty_pages_handled_gracefully():
    """Verify empty pages result in empty paragraph lists and do not disrupt numbering."""
    parser_result = {
        "success": True,
        "error": None,
        "page_count": 3,
        "pages": [
            {"page_number": 1, "text": "Content on page 1", "has_text": True},
            {"page_number": 2, "text": "   \n\n  ", "has_text": False},
            {"page_number": 3, "text": "Content on page 3", "has_text": True},
        ],
    }

    result = prepare_extracted_content(parser_result)
    assert result["success"] is True
    assert result["page_count"] == 3
    assert result["paragraph_count"] == 2

    assert len(result["pages"][0]["paragraphs"]) == 1
    assert result["pages"][0]["paragraphs"][0]["paragraph_id"] == 1
    assert result["pages"][0]["paragraphs"][0]["source_page"] == 1

    # Empty page 2
    assert len(result["pages"][1]["paragraphs"]) == 0
    assert result["pages"][1]["page_number"] == 2

    # Page 3
    assert len(result["pages"][2]["paragraphs"]) == 1
    assert result["pages"][2]["paragraphs"][0]["paragraph_id"] == 2
    assert result["pages"][2]["paragraphs"][0]["source_page"] == 3


def test_rejection_of_failed_parser_result():
    """Verify failed parser output is rejected with a descriptive error."""
    failed_parser_result = {
        "success": False,
        "error": "File not found: 'missing.pdf'",
        "page_count": 0,
        "pages": [],
    }

    result = prepare_extracted_content(failed_parser_result)
    assert result["success"] is False
    assert "File not found" in result["error"]
    assert result["paragraph_count"] == 0
    assert result["pages"] == []


@pytest.mark.parametrize(
    "malformed_input",
    [
        None,
        "not a dict",
        {},
        {"success": True},  # missing pages
        {"success": True, "pages": "not a list"},
        {"success": True, "pages": [None]},
        {"success": True, "pages": [{"page_number": "invalid", "text": "abc"}]},
        {"success": True, "pages": [{"page_number": 1, "text": 123}]},
    ],
)
def test_handling_of_malformed_input(malformed_input):
    """Verify malformed input structures return failure without crashing."""
    result = prepare_extracted_content(malformed_input)
    assert result["success"] is False
    assert result["error"] is not None
    assert result["paragraph_count"] == 0
    assert result["pages"] == []


def test_no_silent_loss_of_non_empty_text():
    """Verify that all non-whitespace tokens from source pages exist in output."""
    raw_page_1 = "Article 1. General Provisions.\nAll individuals are equal before the law.\n\nArticle 2. Scope."
    raw_page_2 = "Article 3. Application.\nThis statute applies to all administrative proceedings."

    parser_result = {
        "success": True,
        "error": None,
        "page_count": 2,
        "pages": [
            {"page_number": 1, "text": raw_page_1, "has_text": True},
            {"page_number": 2, "text": raw_page_2, "has_text": True},
        ],
    }

    result = prepare_extracted_content(parser_result)
    assert result["success"] is True

    # Combine all text words from input
    input_words = set(raw_page_1.split() + raw_page_2.split())

    # Combine all text words from output paragraphs
    output_text = " ".join(p["text"] for page in result["pages"] for p in page["paragraphs"])
    output_words = set(output_text.split())

    # Ensure no input words were lost
    assert input_words.issubset(output_words)

