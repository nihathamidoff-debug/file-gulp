"""Structured content preparation module for PDF extraction results."""

import re
from typing import Any, Dict, List, Optional


def split_into_paragraphs(page_text: str) -> List[str]:
    """Split page text into paragraphs using a conservative strategy.

    Strategy:
    1. If the text contains blank lines (one or more empty lines between text blocks,
       matching r'\\n\\s*\\n'), split on those blank lines.
    2. Documented Fallback: If no blank lines exist, treat the entire non-empty text
       as a single continuous paragraph block rather than aggressively splitting
       by sentence or individual line breaks.
    3. Strip outer whitespace for each candidate paragraph and discard empty blocks.

    Args:
        page_text: The raw text string extracted from a single PDF page.

    Returns:
        A list of non-empty paragraph text strings preserving original order.
    """
    if not page_text or not page_text.strip():
        return []

    # Check for blank lines (two or more newlines possibly separated by whitespace)
    if re.search(r"\n\s*\n", page_text):
        raw_blocks = re.split(r"\n\s*\n+", page_text)
    else:
        # Fallback: treat the entire text on this page as a single paragraph block
        raw_blocks = [page_text]

    paragraphs = []
    for block in raw_blocks:
        stripped = block.strip()
        if stripped:
            paragraphs.append(stripped)

    return paragraphs


def prepare_extracted_content(parser_result: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare structured content from the result of extract_text_from_pdf().

    Validates parser output, segments pages into ordered paragraphs, assigns
    globally sequential paragraph IDs, and tracks source page provenance.

    Args:
        parser_result: The dictionary returned by extract_text_from_pdf().

    Returns:
        A dictionary with the structure:
        {
            "success": bool,
            "error": Optional[str],
            "page_count": int,
            "paragraph_count": int,
            "pages": [
                {
                    "page_number": int,
                    "paragraphs": [
                        {
                            "paragraph_id": int,
                            "text": str,
                            "source_page": int
                        },
                        ...
                    ]
                },
                ...
            ]
        }
    """
    if not isinstance(parser_result, dict):
        return {
            "success": False,
            "error": f"Invalid parser result: expected dict, got {type(parser_result).__name__}",
            "page_count": 0,
            "paragraph_count": 0,
            "pages": [],
        }

    if not parser_result.get("success", False):
        err_msg = parser_result.get("error") or "PDF extraction indicated failure."
        return {
            "success": False,
            "error": f"Cannot prepare content from failed extraction: {err_msg}",
            "page_count": 0,
            "paragraph_count": 0,
            "pages": [],
        }

    raw_pages = parser_result.get("pages")
    if not isinstance(raw_pages, list):
        return {
            "success": False,
            "error": f"Invalid parser result: 'pages' must be a list, got {type(raw_pages).__name__}",
            "page_count": 0,
            "paragraph_count": 0,
            "pages": [],
        }

    prepared_pages: List[Dict[str, Any]] = []
    current_paragraph_id = 1

    for idx, page_data in enumerate(raw_pages):
        if not isinstance(page_data, dict):
            return {
                "success": False,
                "error": f"Malformed page entry at index {idx}: expected dict",
                "page_count": 0,
                "paragraph_count": 0,
                "pages": [],
            }

        page_number = page_data.get("page_number", idx + 1)
        if not isinstance(page_number, int):
            return {
                "success": False,
                "error": f"Malformed page number at index {idx}: expected int",
                "page_count": 0,
                "paragraph_count": 0,
                "pages": [],
            }

        raw_text = page_data.get("text", "")
        if not isinstance(raw_text, str):
            return {
                "success": False,
                "error": f"Malformed page text at index {idx}: expected str",
                "page_count": 0,
                "paragraph_count": 0,
                "pages": [],
            }

        page_paragraphs: List[Dict[str, Any]] = []
        extracted_paragraphs = split_into_paragraphs(raw_text)

        for para_text in extracted_paragraphs:
            page_paragraphs.append({
                "paragraph_id": current_paragraph_id,
                "text": para_text,
                "source_page": page_number,
            })
            current_paragraph_id += 1

        prepared_pages.append({
            "page_number": page_number,
            "paragraphs": page_paragraphs,
        })

    total_paragraphs = current_paragraph_id - 1

    return {
        "success": True,
        "error": None,
        "page_count": len(prepared_pages),
        "paragraph_count": total_paragraphs,
        "pages": prepared_pages,
    }


# Convenience alias matching alternate naming conventions
prepare_content = prepare_extracted_content

