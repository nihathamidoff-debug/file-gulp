"""DOCX parser module for extracting structured paragraphs, tables, and footnotes."""

import os
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET
import docx
from docx.text.paragraph import Paragraph
from docx.table import Table


def _extract_docx_footnotes(doc: docx.Document) -> Dict[str, str]:
    """Extract footnote definitions from the DOCX footnotes part."""
    footnotes_map: Dict[str, str] = {}
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    try:
        for part in doc.part.related_parts.values():
            if getattr(part, "partname", "") == "/word/footnotes.xml":
                root = ET.fromstring(part.blob)
                for fn in root.findall(f".//{w_ns}footnote"):
                    fn_id = fn.attrib.get(f"{w_ns}id")
                    fn_type = fn.attrib.get(f"{w_ns}type")
                    if fn_type not in ("separator", "continuationSeparator"):
                        text_pieces = [t.text for t in fn.findall(f".//{w_ns}t") if t.text]
                        fn_text = "".join(text_pieces).strip()
                        if fn_id and fn_text:
                            footnotes_map[str(fn_id)] = fn_text
                break
    except Exception:
        pass

    return footnotes_map


def extract_text_from_docx(docx_path: str) -> Dict[str, Any]:
    """Extract paragraphs and tables from a DOCX file in document order, associating footnotes.

    Preserves paragraph order, extracts original text, safely ignores empty
    paragraphs, extracts table contents in reading order, assigns stable
    sequential paragraph IDs, and associates footnote citations with their
    referencing text blocks.

    Limitations:
        - DOCX files are flow-based; page numbers cannot be reliably determined
          without a full rendering engine (page_count is set to None).
        - Floating text boxes, headers/footers, comments, and tracked
          changes are not extracted in this initial conservative implementation.

    Args:
        docx_path: Path to the target DOCX file.

    Returns:
        A dictionary with the unified document structure:
        {
            "success": bool,
            "error": Optional[str],
            "source_format": "docx",
            "source_file": str,
            "page_count": None,
            "paragraph_count": int,
            "footnotes_count": int,
            "footnotes": List[Dict[str, str]],
            "pages": [
                {
                    "page_number": None,
                    "paragraphs": [
                        {
                            "paragraph_id": int,
                            "text": str,
                            "source_paragraph": Optional[int],
                            "source_page": None,
                            "content_type": str,
                            "footnotes": List[Dict[str, str]]
                        },
                        ...
                    ]
                }
            ]
        }
    """
    if not isinstance(docx_path, str) or not docx_path.strip():
        return {
            "success": False,
            "error": "A valid DOCX file path string must be provided.",
            "source_format": "docx",
            "source_file": "",
            "page_count": None,
            "paragraph_count": 0,
            "footnotes_count": 0,
            "footnotes": [],
            "pages": [],
        }

    file_name = os.path.basename(docx_path)

    if not os.path.exists(docx_path):
        return {
            "success": False,
            "error": f"File not found: '{docx_path}'",
            "source_format": "docx",
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "footnotes_count": 0,
            "footnotes": [],
            "pages": [],
        }

    if not os.path.isfile(docx_path):
        return {
            "success": False,
            "error": f"Specified path is not a file: '{docx_path}'",
            "source_format": "docx",
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "footnotes_count": 0,
            "footnotes": [],
            "pages": [],
        }

    try:
        doc = docx.Document(docx_path)
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to open or parse DOCX document: {exc}",
            "source_format": "docx",
            "source_file": file_name,
            "page_count": None,
            "paragraph_count": 0,
            "footnotes_count": 0,
            "footnotes": [],
            "pages": [],
        }

    footnotes_map = _extract_docx_footnotes(doc)
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    paragraphs_data: List[Dict[str, Any]] = []
    paragraph_id = 1
    p_index = 1
    table_index = 1

    for child in doc.element.body:
        tag = child.tag
        if tag.endswith("p"):
            para = Paragraph(child, doc)
            raw_text = para.text

            fn_refs = child.findall(f".//{w_ns}footnoteReference")
            para_footnotes = []
            for r in fn_refs:
                rid = r.attrib.get(f"{w_ns}id")
                if rid and str(rid) in footnotes_map:
                    para_footnotes.append({
                        "footnote_id": str(rid),
                        "text": footnotes_map[str(rid)],
                    })

            if raw_text is not None and raw_text.strip():
                paragraphs_data.append({
                    "paragraph_id": paragraph_id,
                    "text": raw_text.strip(),
                    "source_paragraph": p_index,
                    "source_page": None,
                    "content_type": "paragraph",
                    "footnotes": para_footnotes,
                })
                paragraph_id += 1
            elif para_footnotes:
                paragraphs_data.append({
                    "paragraph_id": paragraph_id,
                    "text": "[Footnote Reference]",
                    "source_paragraph": p_index,
                    "source_page": None,
                    "content_type": "footnote_reference",
                    "footnotes": para_footnotes,
                })
                paragraph_id += 1

            p_index += 1

        elif tag.endswith("tbl"):
            table = Table(child, doc)
            for row_idx, row in enumerate(table.rows):
                seen_tc = set()
                row_cells_text = []
                row_footnotes = []
                for cell in row.cells:
                    if cell._tc not in seen_tc:
                        seen_tc.add(cell._tc)
                        c_text = cell.text.strip()
                        if c_text:
                            row_cells_text.append(c_text)
                        for r in cell._tc.findall(f".//{w_ns}footnoteReference"):
                            rid = r.attrib.get(f"{w_ns}id")
                            if rid and str(rid) in footnotes_map:
                                row_footnotes.append({
                                    "footnote_id": str(rid),
                                    "text": footnotes_map[str(rid)],
                                })

                if row_cells_text:
                    row_text = " | ".join(row_cells_text)
                    paragraphs_data.append({
                        "paragraph_id": paragraph_id,
                        "text": row_text,
                        "source_paragraph": None,
                        "source_page": None,
                        "source_table": table_index,
                        "source_row": row_idx + 1,
                        "content_type": "table_row",
                        "footnotes": row_footnotes,
                    })
                    paragraph_id += 1

            table_index += 1

    all_footnotes_list = [
        {"footnote_id": fid, "text": txt}
        for fid, txt in sorted(footnotes_map.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
    ]

    return {
        "success": True,
        "error": None,
        "source_format": "docx",
        "source_file": file_name,
        "page_count": None,
        "paragraph_count": len(paragraphs_data),
        "footnotes_count": len(all_footnotes_list),
        "footnotes": all_footnotes_list,
        "pages": [
            {
                "page_number": None,
                "paragraphs": paragraphs_data,
            }
        ],
    }

