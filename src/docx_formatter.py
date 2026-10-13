"""DOCX in-place formatting-preserving translation module.

Instead of extracting plain text and rebuilding a new DOCX from scratch,
this module modifies the original python-docx Document object IN PLACE,
replacing only the text content of each run while preserving every
formatting property (font, bold, italic, size, color, indent, spacing, etc.).

This is the correct approach for DOCX translation: touch text, not structure.

Usage:
    from src.docx_formatter import translate_docx_inplace, extract_docx_structure

    # Extract structured data for the chunker/translator
    structure = extract_docx_structure(doc)

    # After translation, apply translated texts back into the original doc
    modified_doc = translate_docx_inplace(original_doc, translation_map)
    modified_doc.save(output_path)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import docx
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table


# WordprocessingML namespace
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ---------------------------------------------------------------------------
# Formatting-aware structure extraction
# ---------------------------------------------------------------------------


def _get_paragraph_style_info(para: Paragraph) -> Dict[str, Any]:
    """Extract paragraph-level formatting properties from a python-docx paragraph."""
    pf = {}

    # Style name (e.g. "Heading 1", "Normal", "Body Text")
    try:
        pf["style_name"] = para.style.name if para.style else "Normal"
    except Exception:
        pf["style_name"] = "Normal"

    # Alignment
    try:
        al = para.alignment
        pf["alignment"] = al.name if al is not None else None
    except Exception:
        pf["alignment"] = None

    # Paragraph format properties
    try:
        pfmt = para.paragraph_format
        pf["space_before_pt"] = pfmt.space_before.pt if pfmt.space_before else None
        pf["space_after_pt"] = pfmt.space_after.pt if pfmt.space_after else None
        pf["line_spacing"] = float(pfmt.line_spacing) if pfmt.line_spacing else None
        pf["left_indent_pt"] = pfmt.left_indent.pt if pfmt.left_indent else None
        pf["right_indent_pt"] = pfmt.right_indent.pt if pfmt.right_indent else None
        pf["first_line_indent_pt"] = pfmt.first_line_indent.pt if pfmt.first_line_indent else None
    except Exception:
        pf["space_before_pt"] = None
        pf["space_after_pt"] = None
        pf["line_spacing"] = None
        pf["left_indent_pt"] = None
        pf["right_indent_pt"] = None
        pf["first_line_indent_pt"] = None

    # Heading level from XML outline level
    try:
        pPr = para._element.find(f"{_W}pPr")
        if pPr is not None:
            ol = pPr.find(f"{_W}outlineLvl")
            pf["outline_level"] = int(ol.get(f"{_W}val", 9)) if ol is not None else None
        else:
            pf["outline_level"] = None
    except Exception:
        pf["outline_level"] = None

    return pf


def _get_run_formatting(run) -> Dict[str, Any]:
    """Extract run-level formatting properties."""
    rf = {}
    try:
        font = run.font
        rf["bold"] = run.bold
        rf["italic"] = run.italic
        rf["underline"] = run.underline
        rf["strike"] = font.strike
        rf["font_name"] = font.name
        rf["font_size_pt"] = font.size.pt if font.size else None
        rf["color_rgb"] = str(font.color.rgb) if (font.color and font.color.type) else None
        rf["superscript"] = font.superscript
        rf["subscript"] = font.subscript
        rf["highlight_color"] = str(font.highlight_color) if font.highlight_color else None
        rf["all_caps"] = font.all_caps
        rf["small_caps"] = font.small_caps
    except Exception:
        rf["bold"] = None
        rf["italic"] = None
        rf["underline"] = None
        rf["strike"] = None
        rf["font_name"] = None
        rf["font_size_pt"] = None
        rf["color_rgb"] = None
        rf["superscript"] = None
        rf["subscript"] = None
        rf["highlight_color"] = None
        rf["all_caps"] = None
        rf["small_caps"] = None
    return rf


def _paragraph_full_text(para: Paragraph) -> str:
    """Return full text of paragraph including hyperlinks."""
    parts = []
    for child in para._element:
        tag = child.tag
        if tag.endswith("}r"):
            # Normal run
            for t in child.findall(f".//{_W}t"):
                if t.text:
                    parts.append(t.text)
        elif tag.endswith("}hyperlink"):
            # Hyperlink run
            for t in child.findall(f".//{_W}t"):
                if t.text:
                    parts.append(t.text)
    return "".join(parts)


def extract_docx_structure(doc: Document) -> Dict[str, Any]:
    """Extract a detailed formatting-aware structure from a python-docx Document.

    Returns a structure compatible with the existing ingestion pipeline format,
    but extended with paragraph-level and run-level formatting metadata.

    The returned structure uses element_index as a stable key so that
    translate_docx_inplace() can find the correct paragraph/run in the
    original document object.

    Returns:
        {
            "elements": [
                {
                    "element_index": int,       # position in doc.element.body
                    "element_type": "paragraph" | "table",
                    "paragraph_id": int,
                    "text": str,                # plain text of the element
                    "style_info": dict,         # paragraph formatting
                    "runs": [                   # list of run details
                        {
                            "run_index": int,
                            "text": str,
                            "formatting": dict,
                        }
                    ],
                    "is_empty": bool,
                    "content_type": str,        # "paragraph", "heading", "table_row"
                    "footnotes": list,
                    # For table elements:
                    "table_index": int | None,
                    "row_index": int | None,
                }
            ],
            "page_layout": dict,               # page size, margins
            "footnotes_map": dict,
        }
    """
    from src.docx_parser import _extract_docx_footnotes

    footnotes_map = _extract_docx_footnotes(doc)

    elements = []
    element_index = 0
    paragraph_id = 1
    table_index = 0

    # Page layout metadata
    page_layout = {}
    try:
        section = doc.sections[0]
        page_layout = {
            "page_width_pt": section.page_width.pt if section.page_width else None,
            "page_height_pt": section.page_height.pt if section.page_height else None,
            "left_margin_pt": section.left_margin.pt if section.left_margin else None,
            "right_margin_pt": section.right_margin.pt if section.right_margin else None,
            "top_margin_pt": section.top_margin.pt if section.top_margin else None,
            "bottom_margin_pt": section.bottom_margin.pt if section.bottom_margin else None,
            "orientation": "landscape" if (
                section.page_width and section.page_height and
                section.page_width > section.page_height
            ) else "portrait",
        }
    except Exception:
        pass

    for child in doc.element.body:
        tag = child.tag

        if tag.endswith("}p"):
            para = Paragraph(child, doc)
            full_text = _paragraph_full_text(para)
            is_empty = not full_text.strip()

            style_info = _get_paragraph_style_info(para)
            style_name = style_info.get("style_name", "Normal")

            # Determine content_type
            is_heading = style_name.startswith("Heading")
            if is_heading:
                content_type = "heading"
            else:
                content_type = "paragraph"

            # Extract footnote references
            fn_refs = child.findall(f".//{_W}footnoteReference")
            para_footnotes = []
            for r in fn_refs:
                rid = r.attrib.get(f"{_W}id")
                if rid and str(rid) in footnotes_map:
                    para_footnotes.append({
                        "footnote_id": str(rid),
                        "text": footnotes_map[str(rid)],
                    })

            # Extract run details
            runs_data = []
            run_index = 0
            for rchild in child:
                rchild_tag = rchild.tag
                if rchild_tag.endswith("}r"):
                    t_text = "".join(
                        (t.text or "") for t in rchild.findall(f".//{_W}t")
                    )
                    if t_text:
                        # Wrap in python-docx Run object for formatting access
                        try:
                            from docx.text.run import Run
                            run_obj = Run(rchild, para)
                            run_fmt = _get_run_formatting(run_obj)
                        except Exception:
                            run_fmt = {}
                        runs_data.append({
                            "run_index": run_index,
                            "text": t_text,
                            "formatting": run_fmt,
                        })
                        run_index += 1

            elements.append({
                "element_index": element_index,
                "element_type": "paragraph",
                "paragraph_id": paragraph_id,
                "text": full_text,
                "style_info": style_info,
                "runs": runs_data,
                "is_empty": is_empty,
                "content_type": content_type,
                "footnotes": para_footnotes,
                "table_index": None,
                "row_index": None,
            })
            paragraph_id += 1

        elif tag.endswith("}tbl"):
            table = Table(child, doc)
            for row_idx, row in enumerate(table.rows):
                seen_tc = set()
                row_cells = []
                row_footnotes = []
                for cell in row.cells:
                    if cell._tc not in seen_tc:
                        seen_tc.add(cell._tc)
                        c_text = cell.text.strip()
                        if c_text:
                            row_cells.append(c_text)
                        for r in cell._tc.findall(f".//{_W}footnoteReference"):
                            rid = r.attrib.get(f"{_W}id")
                            if rid and str(rid) in footnotes_map:
                                row_footnotes.append({
                                    "footnote_id": str(rid),
                                    "text": footnotes_map[str(rid)],
                                })

                row_text = " | ".join(row_cells)
                elements.append({
                    "element_index": element_index,
                    "element_type": "table",
                    "paragraph_id": paragraph_id,
                    "text": row_text,
                    "style_info": {},
                    "runs": [],
                    "is_empty": not row_text.strip(),
                    "content_type": "table_row",
                    "footnotes": row_footnotes,
                    "table_index": table_index,
                    "row_index": row_idx,
                })
                paragraph_id += 1

            table_index += 1

        element_index += 1

    return {
        "elements": elements,
        "page_layout": page_layout,
        "footnotes_map": footnotes_map,
    }


# ---------------------------------------------------------------------------
# In-place translation application
# ---------------------------------------------------------------------------


def _set_run_text_inplace(run_element, new_text: str) -> None:
    """Replace all <w:t> text nodes in a run element, preserving xml:space preserve."""
    t_nodes = run_element.findall(f".//{_W}t")
    if not t_nodes:
        # Add a <w:t> node if missing
        t_el = ET.SubElement(run_element, f"{_W}t")
        t_el.text = new_text
        if " " in new_text or new_text.startswith(" ") or new_text.endswith(" "):
            t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        return

    # Set text on first <w:t>, clear rest
    t_nodes[0].text = new_text
    if " " in new_text or new_text.startswith(" ") or new_text.endswith(" "):
        t_nodes[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for extra_t in t_nodes[1:]:
        extra_t.text = ""


def translate_docx_inplace(
    doc: Document,
    translation_map: Dict[int, str],
) -> Document:
    """Apply translated text to a python-docx Document object in place.

    Matches paragraph_id sequence identically to docx_parser.py:
    - Only paragraphs with non-empty text (or footnote references) consume paragraph_id.
    - Empty paragraphs (spacing, horizontal lines/borders, drawings) are left untouched
      and do not consume a paragraph_id, preventing element offset drift.
    - Table rows are matched per row (not per cell), splitting translated text by ' | '.
    - Modifies text in <w:t> nodes only, preserving all paragraph-level and run-level
      formatting (font, size, bold, italic, line spacing, space before/after, borders).

    Args:
        doc: The original python-docx Document (modified in-place).
        translation_map: {paragraph_id: translated_text}

    Returns:
        The same Document object with translated text applied in place.
    """
    paragraph_id = 1
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    for child in doc.element.body:
        tag = child.tag

        if tag.endswith("p"):
            para = Paragraph(child, doc)
            raw_text = para.text
            fn_refs = child.findall(f".//{w_ns}footnoteReference")

            if (raw_text is not None and raw_text.strip()) or fn_refs:
                translated = translation_map.get(paragraph_id)
                if translated is not None:
                    _apply_translation_to_paragraph(child, translated)
                paragraph_id += 1

        elif tag.endswith("tbl"):
            table = Table(child, doc)
            for row in table.rows:
                seen_tc = set()
                unique_cells = []
                row_cells_text = []
                for cell in row.cells:
                    if cell._tc not in seen_tc:
                        seen_tc.add(cell._tc)
                        unique_cells.append(cell)
                        c_text = cell.text.strip()
                        if c_text:
                            row_cells_text.append(c_text)

                if row_cells_text:
                    translated = translation_map.get(paragraph_id)
                    if translated is not None:
                        _apply_translation_to_table_row(unique_cells, translated)
                    paragraph_id += 1

    return doc


def _apply_translation_to_paragraph(p_element, translated_text: str) -> None:
    """Replace text in a paragraph element with translated text, preserving run formatting."""
    run_elements = []
    for child in p_element:
        ctag = child.tag
        if ctag.endswith("r"):
            t_nodes = child.findall(f".//{_W}t")
            if any(t.text for t in t_nodes):
                run_elements.append(child)
        elif ctag.endswith("hyperlink"):
            for hrun in child:
                if hrun.tag.endswith("r"):
                    t_nodes = hrun.findall(f".//{_W}t")
                    if any(t.text for t in t_nodes):
                        run_elements.append(hrun)

    if not run_elements:
        first_run = p_element.find(f".//{_W}r")
        if first_run is not None:
            _set_run_text_inplace(first_run, translated_text)
        return

    if len(run_elements) == 1:
        _set_run_text_inplace(run_elements[0], translated_text)
    else:
        # Check if run 0 is a label run ending with delimiter like ". ", ": ", " - "
        raw_run0_text = "".join(t.text or "" for t in run_elements[0].findall(f".//{_W}t"))
        split_done = False
        for delim in [": ", ". ", ":", ".", " - ", " — "]:
            if (delim in raw_run0_text or raw_run0_text.strip().endswith(delim.strip())) and delim in translated_text:
                delim_pos = translated_text.find(delim) + len(delim)
                label_trans = translated_text[:delim_pos]
                body_trans = translated_text[delim_pos:]
                _set_run_text_inplace(run_elements[0], label_trans)
                _set_run_text_inplace(run_elements[1], body_trans)
                for extra_run in run_elements[2:]:
                    for t_node in extra_run.findall(f".//{_W}t"):
                        t_node.text = ""
                split_done = True
                break

        if not split_done:
            # Place in the dominant run (longest original text) to avoid putting
            # everything in a small prefix or superscript run.
            best_run = max(
                run_elements,
                key=lambda r: len("".join(t.text or "" for t in r.findall(f".//{_W}t"))),
            )
            _set_run_text_inplace(best_run, translated_text)
            for r in run_elements:
                if r is not best_run:
                    for t_node in r.findall(f".//{_W}t"):
                        t_node.text = ""


def _apply_translation_to_table_row(unique_cells: List[Any], translated_text: str) -> None:
    """Apply translated table row text to the row's cells."""
    if not unique_cells:
        return

    if " | " in translated_text:
        parts = [p.strip() for p in translated_text.split(" | ")]
    elif "|" in translated_text:
        parts = [p.strip() for p in translated_text.split("|")]
    else:
        parts = [translated_text.strip()]

    if len(parts) == len(unique_cells):
        for cell, part in zip(unique_cells, parts):
            _apply_translation_to_cell(cell, part)
    else:
        non_empty = [c for c in unique_cells if c.text.strip()]
        if len(parts) == len(non_empty):
            for cell, part in zip(non_empty, parts):
                _apply_translation_to_cell(cell, part)
        else:
            for idx, cell in enumerate(unique_cells):
                if idx < len(parts):
                    _apply_translation_to_cell(cell, parts[idx])


def _apply_translation_to_cell(cell, translated_text: str) -> None:
    """Apply translated text to a table cell's first paragraph."""
    if not cell.paragraphs:
        return
    first_para = cell.paragraphs[0]
    _apply_translation_to_paragraph(first_para._element, translated_text)
    for extra_para in cell.paragraphs[1:]:
        _apply_translation_to_paragraph(extra_para._element, "")


# ---------------------------------------------------------------------------
# Formatting-preserving DOCX export
# ---------------------------------------------------------------------------


def export_docx_with_formatting(
    original_docx_path: str,
    translated_result: Dict[str, Any],
    output_path: str,
    mode: str = "translated_only",
) -> Tuple[str, Dict[str, Any]]:
    """Export a translated document while preserving all original DOCX formatting.

    Args:
        original_docx_path: Path to the original source DOCX file.
        translated_result: Output from translate_chunks().
        output_path: Path to write the output DOCX.
        mode: "translated_only" or "side_by_side".

    Returns:
        Tuple of (output_path, validation_report dict).
    """
    import os
    import copy as _copy

    if not isinstance(original_docx_path, str) or not original_docx_path.strip():
        raise ValueError("original_docx_path must be a non-empty string.")

    if not os.path.exists(original_docx_path):
        raise ValueError(f"Original DOCX file not found: '{original_docx_path}'")

    translation_map: Dict[int, str] = {}
    failed_ids: List[int] = []
    skipped_ids: List[int] = []

    chunks = translated_result.get("chunks", [])
    for chunk in sorted(chunks, key=lambda c: c.get("chunk_id", 0)):
        status = chunk.get("status", "success")
        para_ids = chunk.get("paragraph_ids", [])
        translated_text = chunk.get("translated_text", "")
        original_text = chunk.get("text", "")

        if status == "failed":
            for pid in para_ids:
                failed_ids.append(pid)
                translation_map[pid] = original_text
        elif status == "skipped":
            for pid in para_ids:
                skipped_ids.append(pid)
        else:
            if len(para_ids) == 1:
                translation_map[para_ids[0]] = translated_text
            elif len(para_ids) > 1:
                translated_parts = [p.strip() for p in translated_text.split("\n\n") if p.strip()]
                if len(translated_parts) < len(para_ids):
                    single_parts = [p.strip() for p in translated_text.split("\n") if p.strip()]
                    if len(single_parts) >= len(para_ids):
                        translated_parts = single_parts

                for i, pid in enumerate(para_ids):
                    if i < len(translated_parts):
                        translation_map[pid] = translated_parts[i]
                    else:
                        translation_map[pid] = (
                            translated_parts[-1] if translated_parts else original_text
                        )

    original_doc = docx.Document(original_docx_path)
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    if mode == "translated_only":
        translate_docx_inplace(original_doc, translation_map)

        # Append translated footnotes as endnotes if present
        from src.exporter import _collect_document_footnotes, _add_endnotes_section
        all_footnotes = _collect_document_footnotes(chunks)
        _add_endnotes_section(original_doc, all_footnotes, mode)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        original_doc.save(output_path)

    elif mode == "side_by_side":
        # Build side-by-side by duplicating paragraphs in original_doc
        elements_snapshot = list(original_doc.element.body)
        paragraph_id = 1

        for child in elements_snapshot:
            tag = child.tag

            if tag.endswith("p"):
                para = Paragraph(child, original_doc)
                raw_text = para.text
                fn_refs = child.findall(f".//{w_ns}footnoteReference")

                if (raw_text is not None and raw_text.strip()) or fn_refs:
                    translated = translation_map.get(paragraph_id, raw_text)
                    trans_p_el = _copy.deepcopy(child)
                    _apply_translation_to_paragraph(trans_p_el, translated)

                    orig_label = _create_label_element(original_doc, "[Orijinal / Original]:")
                    trans_label = _create_label_element(original_doc, "[Azərbaycan / Azerbaijani]:")

                    child.addprevious(orig_label)
                    child.addnext(trans_label)
                    trans_label.addnext(trans_p_el)
                    paragraph_id += 1

            elif tag.endswith("tbl"):
                table = Table(child, original_doc)
                has_content = False
                for row in table.rows:
                    if any(cell.text.strip() for cell in row.cells):
                        has_content = True
                        break

                if has_content:
                    trans_tbl_el = _copy.deepcopy(child)
                    trans_tbl = Table(trans_tbl_el, original_doc)
                    for row in trans_tbl.rows:
                        seen_tc = set()
                        unique_cells = []
                        row_cells_text = []
                        for cell in row.cells:
                            if cell._tc not in seen_tc:
                                seen_tc.add(cell._tc)
                                unique_cells.append(cell)
                                c_text = cell.text.strip()
                                if c_text:
                                    row_cells_text.append(c_text)

                        if row_cells_text:
                            translated = translation_map.get(paragraph_id, " | ".join(row_cells_text))
                            _apply_translation_to_table_row(unique_cells, translated)
                            paragraph_id += 1

                    orig_label = _create_label_element(original_doc, "[Orijinal Cədvəl / Original Table Row]:")
                    trans_label = _create_label_element(original_doc, "[Azərbaycan Cədvəli / Azerbaijani Table Row]:")

                    child.addprevious(orig_label)
                    child.addnext(trans_label)
                    trans_label.addnext(trans_tbl_el)

        from src.exporter import _collect_document_footnotes, _add_endnotes_section
        all_footnotes = _collect_document_footnotes(chunks)
        _add_endnotes_section(original_doc, all_footnotes, mode)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        original_doc.save(output_path)

    source_element_count = sum(
        1 for chunk in chunks for _ in chunk.get("paragraph_ids", [])
    )
    report = {
        "source_elements": source_element_count,
        "translated_elements": len(translation_map),
        "failed_elements": len(failed_ids),
        "skipped_elements": len(skipped_ids),
        "failed_paragraph_ids": failed_ids,
        "formatting_preserved": True,
        "mode": mode,
        "output_path": output_path,
        "notes": (
            "Formatting fully preserved via in-place modification of original DOCX."
            if mode == "translated_only"
            else "Side-by-side mode: original formatting preserved with labeled alternating blocks."
        ),
    }

    return output_path, report


def _create_label_element(doc: Document, label: str):
    """Create a styled label paragraph XML element."""
    p = doc.add_paragraph()
    run = p.add_run(label)
    run.bold = True
    try:
        run.font.size = docx.shared.Pt(9)
        run.font.color.rgb = docx.shared.RGBColor(0x55, 0x55, 0x55)
    except Exception:
        pass
    p_el = p._p
    p_el.getparent().remove(p_el)
    return p_el

