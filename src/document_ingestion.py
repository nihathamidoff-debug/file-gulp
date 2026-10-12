"""Document ingestion layer: unified format dispatching for PDF and DOCX files."""

import os
from typing import Any, Dict, List

from src.pdf_parser import extract_text_from_pdf
from src.content_preparation import prepare_extracted_content
from src.docx_parser import extract_text_from_docx

SUPPORTED_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
}


def ingest_document(file_path: str) -> Dict[str, Any]:
    """Ingest a document (PDF or DOCX) into a unified structured representation.

    Args:
        file_path: Path to the target file.

    Returns:
        A dictionary with the unified document structure:
        {
            "success": bool,
            "error": Optional[str],
            "source_format": "pdf" | "docx",
            "source_file": str,
            "page_count": Optional[int],
            "paragraph_count": int,
            "pages": [
                {
                    "page_number": Optional[int],
                    "paragraphs": [
                        {
                            "paragraph_id": int,
                            "text": str,
                            "source_page": Optional[int],
                            "source_paragraph": Optional[int]
                        },
                        ...
                    ]
                }
            ]
        }
    """
    if not isinstance(file_path, str) or not file_path.strip():
        return {
            "success": False,
            "error": "A valid file path string must be provided.",
            "source_format": "unknown",
            "source_file": "",
            "page_count": None,
            "paragraph_count": 0,
            "pages": [],
        }

    file_name = os.path.basename(file_path)
    _, ext = os.path.splitext(file_path)
    ext_lower = ext.lower()

    if not os.path.exists(file_path):
        return {
            "success": False,
            "error": f"File not found: '{file_path}'",
            "source_format": SUPPORTED_FORMATS.get(ext_lower, "unknown"),
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "pages": [],
        }

    if not os.path.isfile(file_path):
        return {
            "success": False,
            "error": f"Specified path is not a file: '{file_path}'",
            "source_format": SUPPORTED_FORMATS.get(ext_lower, "unknown"),
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "pages": [],
        }

    if ext_lower not in SUPPORTED_FORMATS:
        supported_list = ", ".join(sorted(SUPPORTED_FORMATS.keys()))
        return {
            "success": False,
            "error": f"Unsupported file format '{ext}'. Supported formats: {supported_list}",
            "source_format": "unsupported",
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "pages": [],
        }

    format_type = SUPPORTED_FORMATS[ext_lower]

    if format_type == "pdf":
        raw_result = extract_text_from_pdf(file_path)
        if not raw_result.get("success", False):
            return {
                "success": False,
                "error": raw_result.get("error", "PDF extraction failed."),
                "source_format": "pdf",
                "source_file": file_name,
                "page_count": 0,
                "paragraph_count": 0,
                "pages": [],
            }

        prepared = prepare_extracted_content(raw_result)
        prepared["source_format"] = "pdf"
        prepared["source_file"] = file_name
        return prepared

    elif format_type == "docx":
        return extract_text_from_docx(file_path)

    # Fallback for future formats
    return {
        "success": False,
        "error": f"Handler not implemented for format: '{format_type}'",
        "source_format": format_type,
        "source_file": file_name,
        "page_count": None,
        "paragraph_count": 0,
        "pages": [],
    }

