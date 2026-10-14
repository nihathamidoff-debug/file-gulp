"""DOCX document export module for translated academic documents.

Assembles translated chunks (from src/translator.py) into a clean, formatted
Microsoft Word (.docx) file. Supports both translated-only and side-by-side
(bilingual) export modes.

Key Design Decisions & Documented Limitations
---------------------------------------------
1. Chunk Ordering & Paragraph Integrity:
   Chunks are sorted by chunk_id and iterated in document reading order.
   Paragraphs within each chunk are preserved.

2. Modes:
   - "translated_only" (default): Generates clean Azerbaijani document.
     Failed chunks retain original text marked with a warning label.
   - "side_by_side": Alternating blocks with bold [Orijinal / Original]
     and [Azərbaycan / Azerbaijani] labels for side-by-side comparison.

3. Table Row Handling & Structure Limitation:
   The ingestion/chunking layer extracts Word table rows as flattened string
   representations joined by ' | ' (e.g. 'col1 | col2').
   The exporter reconstructs table rows by splitting on '|' and creating
   Word Table elements with 'Table Grid' styling.
   *Known Limitation*: Original cell formatting, custom column widths,
   cell background colors, and merged cells (colspans/rowspans) cannot be
   recovered because layout metadata was flattened during text extraction.

4. Footnotes as Numbered Endnotes & Native Footnote Limitation:
   True Word footnotes require complex OPC OpenXML part relationships
   (word/footnotes.xml) not natively supported for generation by python-docx.
   Therefore, footnotes are appended as a numbered "Qeydlər / Endnotes" section
   at the end of the document, with clear disclaimers.
   *Known Limitation*: These are document endnotes, not native Word footnotes.
"""

import os
from typing import Any, Dict, List, Optional
import docx
from docx import Document
from docx.table import Table


# Supported export modes
SUPPORTED_MODES = ("translated_only", "side_by_side")


def _collect_document_footnotes(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Gather unique footnotes across all chunks in document appearance order.

    Deduplicates by footnote_id. Prioritizes translated footnote versions if
    available.

    Args:
        chunks: List of chunk dictionaries.

    Returns:
        List of unique footnote dictionaries in document order.
    """
    fn_map: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []

    for chunk in chunks:
        # Check translated_footnotes first
        for fn in chunk.get("translated_footnotes", []):
            fid = str(fn.get("footnote_id", "")).strip()
            if not fid:
                continue
            if fid not in fn_map:
                ordered_ids.append(fid)
                fn_map[fid] = fn
            else:
                # If existing entry has no translated_text, but this one does, update it
                if not fn_map[fid].get("translated_text") and fn.get("translated_text"):
                    fn_map[fid] = fn

        # Also check raw footnotes (e.g. from failed chunks or untranslated runs)
        for fn in chunk.get("footnotes", []):
            fid = str(fn.get("footnote_id", "")).strip()
            if not fid:
                continue
            if fid not in fn_map:
                ordered_ids.append(fid)
                fn_map[fid] = {
                    "footnote_id": fid,
                    "text": fn.get("text", ""),
                    "translated_text": None,
                    "translation_error": None,
                }

    return [fn_map[fid] for fid in ordered_ids]


def _add_table_from_text(doc: Document, text: str) -> Optional[Table]:
    """Reconstruct a Word table from flattened text separated by '|'.

    Handles single and multi-line table rows.

    Args:
        doc: python-docx Document instance.
        text: Flattened table text string.

    Returns:
        Table instance if created, or None if text is empty.
    """
    cleaned_text = text.replace("\r\n", "\n").strip()
    if not cleaned_text:
        return None

    lines = [line.strip() for line in cleaned_text.split("\n") if line.strip()]
    if not lines:
        return None

    parsed_rows: List[List[str]] = []
    for line in lines:
        if "|" in line:
            cells = [c.strip() for c in line.split("|")]
        else:
            cells = [line]
        parsed_rows.append(cells)

    max_cols = max(len(r) for r in parsed_rows)
    if max_cols == 0:
        return None

    table = doc.add_table(rows=len(parsed_rows), cols=max_cols)
    try:
        table.style = "Table Grid"
    except Exception:
        pass  # Fall back to default table style if Table Grid is absent

    for r_idx, row_cells in enumerate(parsed_rows):
        for c_idx, cell_value in enumerate(row_cells):
            table.rows[r_idx].cells[c_idx].text = cell_value

    return table


def _add_paragraphs(doc: Document, text: str) -> None:
    """Add multi-line or multi-paragraph text as Word paragraphs.

    Args:
        doc: Document instance.
        text: Text to add.
    """
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return

    sub_paras = [sp.strip() for sp in cleaned.split("\n\n") if sp.strip()]
    if not sub_paras:
        doc.add_paragraph(cleaned)
    else:
        for sp in sub_paras:
            doc.add_paragraph(sp)


def _safe_add_heading(doc: Document, text: str, level: int = 1):
    """Safely add a heading to a python-docx Document.

    Word templates and existing documents frequently lack built-in English heading
    styles like 'Heading 2' (e.g. localized Word installations, minimal templates,
    or custom style sets), which causes python-docx to raise KeyError.

    This function attempts:
    1. Standard doc.add_heading(text, level=level).
    2. Any existing heading style in doc.styles (e.g. 'Heading 1', 'Heading 2', or localized).
    3. A directly formatted bold paragraph with proper heading size and spacing.
    """
    try:
        return doc.add_heading(text, level=level)
    except (KeyError, ValueError):
        pass

    # Try available heading styles from doc.styles
    styles = getattr(doc, "styles", None)
    if styles is not None:
        target_name = f"Heading {level}"
        try:
            if target_name in styles:
                return doc.add_paragraph(text, style=target_name)
        except Exception:
            pass

        for alt_level in (1, 2, 3, 4):
            alt_name = f"Heading {alt_level}"
            try:
                if alt_name in styles:
                    return doc.add_paragraph(text, style=alt_name)
            except Exception:
                pass

        for s in styles:
            s_name = getattr(s, "name", "")
            if s_name and ("heading" in s_name.lower() or "überschrift" in s_name.lower() or "titre" in s_name.lower()):
                try:
                    return doc.add_paragraph(text, style=s_name)
                except Exception:
                    pass

    # Fallback to directly formatted bold paragraph
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    try:
        from docx.shared import Pt
        if level == 1:
            run.font.size = Pt(16)
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
        elif level == 2:
            run.font.size = Pt(13)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
        else:
            run.font.size = Pt(11)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
    except Exception:
        pass
    return p


def _add_endnotes_section(
    doc: Document, footnotes: List[Dict[str, Any]], mode: str
) -> None:
    """Append footnotes as a numbered endnotes section at the end of the document.

    Note: These are document endnotes, not native Word footnotes.

    Args:
        doc: Document instance.
        footnotes: List of unique footnote dictionaries.
        mode: "translated_only" or "side_by_side".
    """
    if not footnotes:
        return

    # Guard against duplicate endnotes
    if getattr(doc, "_endnotes_section_added", False):
        return

    for p in doc.paragraphs:
        if p.text and p.text.strip() == "Qeydlər / Endnotes":
            return

    doc._endnotes_section_added = True

    # Deduplicate footnotes by footnote_id preserving order
    seen_ids = set()
    unique_footnotes: List[Dict[str, Any]] = []
    for fn in footnotes:
        fid = str(fn.get("footnote_id", "")).strip()
        if fid and fid in seen_ids:
            continue
        if fid:
            seen_ids.add(fid)
        unique_footnotes.append(fn)

    if not unique_footnotes:
        return

    # Add section heading safely (handles missing 'Heading 2' style)
    _safe_add_heading(doc, "Qeydlər / Endnotes", level=2)

    # Add explanatory note
    disclaimer = doc.add_paragraph()
    disclaimer_run = disclaimer.add_run(
        "[Qeyd: Bu qeydlər sənədin sonunda sonluq qeydləri (endnotes) kimi təqdim olunur. / "
        "Note: These references are formatted as document endnotes, not native Word footnotes.]"
    )
    disclaimer_run.italic = True

    for fn in unique_footnotes:
        fn_id = fn.get("footnote_id", "?")
        orig_text = fn.get("text", "")
        trans_text = fn.get("translated_text")
        fn_err = fn.get("translation_error")

        if mode == "side_by_side":
            p_orig = doc.add_paragraph()
            p_orig.add_run(f"[{fn_id}] [Orijinal / Original]:\n").bold = True
            p_orig.add_run(orig_text)

            p_trans = doc.add_paragraph()
            if fn_err:
                p_trans.add_run(
                    f"[{fn_id}] [Azərbaycan - UĞURSUZ OLDU / FAILED: {fn_err}]:\n"
                ).bold = True
                p_trans.add_run(orig_text)
            elif trans_text:
                p_trans.add_run(f"[{fn_id}] [Azərbaycan / Azerbaijani]:\n").bold = True
                p_trans.add_run(trans_text)
            else:
                p_trans.add_run(f"[{fn_id}] [Azərbaycan / Azerbaijani]:\n").bold = True
                p_trans.add_run(orig_text)
        else:
            # mode == "translated_only"
            p = doc.add_paragraph()
            if fn_err:
                p.add_run(
                    f"[{fn_id}] [TƏRCÜMƏ UĞURSUZ OLDU / TRANSLATION FAILED: {fn_err}]: "
                ).bold = True
                p.add_run(orig_text)
            elif trans_text:
                p.add_run(f"[{fn_id}] ").bold = True
                p.add_run(trans_text)
            else:
                p.add_run(f"[{fn_id}] ").bold = True
                p.add_run(orig_text)


def export_to_docx(
    translated_result: Dict[str, Any],
    output_path: str,
    mode: str = "translated_only",
    original_docx_path: Optional[str] = None,
) -> str:
    """Export translated document chunks into a formatted DOCX document.

    Preserves chunk reading order, paragraph structure, reconstructed table rows,
    and associated footnotes (as numbered endnotes).

    When original_docx_path is provided (or present in translated_result['original_docx_path']),
    preserves original DOCX formatting in-place using src.docx_formatter.

    Args:
        translated_result: Output dictionary from translate_chunks() in src/translator.py.
        output_path: Target path for the generated .docx file.
        mode: Export mode. Supported values:
            - "translated_only": Output translated text only. Failed chunks retain
              original text marked with a warning header.
            - "side_by_side": Output both original and translated text in alternating
              labeled paragraphs.
        original_docx_path: Optional path to the original source DOCX file for
            in-place formatting preservation.

    Returns:
        The output_path string where the document was saved.

    Raises:
        ValueError: If translated_result is invalid, failed, mode is unsupported,
            or original_docx_path is specified but does not exist.
    """
    # 1. Validate inputs
    if not isinstance(translated_result, dict):
        raise ValueError(
            f"Invalid translated_result: expected dict, got {type(translated_result).__name__}"
        )

    if not translated_result.get("success", False):
        err = translated_result.get("error") or "Translation indicated failure."
        raise ValueError(f"Cannot export failed translation result: {err}")

    if not isinstance(output_path, str) or not output_path.strip():
        raise ValueError("output_path must be a non-empty string.")

    if mode not in SUPPORTED_MODES:
        supported = ", ".join(repr(m) for m in SUPPORTED_MODES)
        raise ValueError(f"Unsupported mode '{mode}'. Supported modes: {supported}")

    chunks = translated_result.get("chunks", [])
    if not isinstance(chunks, list):
        raise ValueError("Malformed translated_result: 'chunks' must be a list.")

    # 2. Check for in-place formatting preservation using original DOCX source
    orig_path = original_docx_path or translated_result.get("original_docx_path")
    if orig_path:
        if not os.path.exists(orig_path):
            raise ValueError(f"Original DOCX file not found: '{orig_path}'")
        from src.docx_formatter import export_docx_with_formatting
        saved_path, _ = export_docx_with_formatting(
            original_docx_path=orig_path,
            translated_result=translated_result,
            output_path=output_path,
            mode=mode,
        )
        return saved_path

    # 3. Fallback: Initialize new DOCX document for plain-text rebuilding (e.g. PDF sources)
    doc = Document()

    # 4. Sort chunks by chunk_id to guarantee sequential document order
    sorted_chunks = sorted(chunks, key=lambda c: c.get("chunk_id", 0))

    # 4. Process each chunk
    for chunk in sorted_chunks:
        status = chunk.get("status", "success")
        orig_text = chunk.get("text", "")
        trans_text = chunk.get("translated_text", "")
        error_msg = chunk.get("translation_error")
        content_types = chunk.get("content_types", [])
        is_table = "table_row" in content_types

        # Skip empty chunks
        if status == "skipped" and not orig_text.strip():
            continue

        # Handle failed chunk: retain original text with warning
        if status == "failed":
            err_str = error_msg or "Unknown translation error"
            if mode == "side_by_side":
                if is_table:
                    p1 = doc.add_paragraph()
                    p1.add_run("[Orijinal Cədvəl / Original Table Row]:").bold = True
                    _add_table_from_text(doc, orig_text)
                    p2 = doc.add_paragraph()
                    p2.add_run(
                        f"[Tərcümə Cədvəl - UĞURSUZ OLDU / FAILED: {err_str}]:"
                    ).bold = True
                    _add_table_from_text(doc, orig_text)
                else:
                    p1 = doc.add_paragraph()
                    p1.add_run("[Orijinal / Original]:\n").bold = True
                    p1.add_run(orig_text)
                    p2 = doc.add_paragraph()
                    p2.add_run(
                        f"[Azərbaycan - UĞURSUZ OLDU / FAILED: {err_str}]:\n"
                    ).bold = True
                    p2.add_run(orig_text)
            else:
                # mode == "translated_only"
                p = doc.add_paragraph()
                p.add_run(
                    f"[TƏRCÜMƏ UĞURSUZ OLDU / TRANSLATION FAILED: {err_str}]\n"
                ).bold = True
                if is_table:
                    _add_table_from_text(doc, orig_text)
                else:
                    p.add_run(orig_text)
            continue

        # Handle successful chunk
        content_to_render = trans_text if trans_text.strip() else orig_text

        if mode == "side_by_side":
            if is_table:
                p1 = doc.add_paragraph()
                p1.add_run("[Orijinal Cədvəl / Original Table Row]:").bold = True
                _add_table_from_text(doc, orig_text)
                p2 = doc.add_paragraph()
                p2.add_run("[Azərbaycan Cədvəli / Azerbaijani Table Row]:").bold = True
                _add_table_from_text(doc, content_to_render)
            else:
                p1 = doc.add_paragraph()
                p1.add_run("[Orijinal / Original]:\n").bold = True
                p1.add_run(orig_text)
                p2 = doc.add_paragraph()
                p2.add_run("[Azərbaycan / Azerbaijani]:\n").bold = True
                p2.add_run(content_to_render)
        else:
            # mode == "translated_only"
            if is_table:
                _add_table_from_text(doc, content_to_render)
            else:
                _add_paragraphs(doc, content_to_render)

    # 5. Append document-wide footnotes as numbered endnotes
    all_footnotes = _collect_document_footnotes(sorted_chunks)
    _add_endnotes_section(doc, all_footnotes, mode)

    # 6. Ensure target directory exists and save
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    doc.save(output_path)
    return output_path

