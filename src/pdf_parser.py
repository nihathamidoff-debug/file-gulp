"""PDF parser module for extracting text page-by-page from PDF documents."""

import os
from typing import Any, Dict, List
import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> Dict[str, Any]:
    """Extract text from a PDF file page by page.

    Args:
        pdf_path: Path to the target PDF file.

    Returns:
        A dictionary with the structure:
        {
            "success": bool,
            "error": Optional[str],
            "page_count": int,
            "pages": [
                {
                    "page_number": int,  # 1-based index
                    "text": str,
                    "has_text": bool
                },
                ...
            ]
        }
    """
    if not isinstance(pdf_path, str) or not pdf_path.strip():
        return {
            "success": False,
            "error": "A valid PDF file path string must be provided.",
            "page_count": 0,
            "pages": [],
        }

    if not os.path.exists(pdf_path):
        return {
            "success": False,
            "error": f"File not found: '{pdf_path}'",
            "page_count": 0,
            "pages": [],
        }

    if not os.path.isfile(pdf_path):
        return {
            "success": False,
            "error": f"Specified path is not a file: '{pdf_path}'",
            "page_count": 0,
            "pages": [],
        }

    doc = None
    try:
        doc = fitz.open(pdf_path)

        if not doc.is_pdf:
            return {
                "success": False,
                "error": f"File is not a valid PDF document: '{pdf_path}'",
                "page_count": 0,
                "pages": [],
            }

        pages_data: List[Dict[str, Any]] = []
        page_count = len(doc)

        for index in range(page_count):
            page = doc[index]
            page_text = page.get_text()
            has_text = bool(page_text.strip())

            pages_data.append({
                "page_number": index + 1,
                "text": page_text,
                "has_text": has_text,
            })

        return {
            "success": True,
            "error": None,
            "page_count": page_count,
            "pages": pages_data,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to open or parse PDF document: {exc}",
            "page_count": 0,
            "pages": [],
        }
    finally:
        if doc is not None:
            doc.close()

