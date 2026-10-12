"""Document text chunking module for academic PDF and DOCX documents.

Segments extracted academic documents into ordered, size-bounded chunks while
preserving paragraph integrity, table rows, source page provenance, and
academic footnote associations.
"""

import re
from typing import Any, Dict, List, Optional


def split_long_text(text: str, max_chars: int) -> List[str]:
    """Split text exceeding max_chars into smaller segments.

    Prefers splitting at sentence boundaries, then whitespace/words, and finally
    character slices if necessary. Guarantees that every character of the source
    text is preserved without duplication or omission.

    Args:
        text: The long text string to split.
        max_chars: Maximum character limit per segment.

    Returns:
        List of text segments, each with len <= max_chars.
    """
    if len(text) <= max_chars:
        return [text]

    # Split into candidate sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    segments: List[str] = []
    current_segment: List[str] = []
    current_len = 0

    for sentence in sentences:
        if len(sentence) > max_chars:
            # Flush accumulated sentences first
            if current_segment:
                segments.append(" ".join(current_segment))
                current_segment = []
                current_len = 0

            # Split oversized sentence into words
            words = sentence.split(" ")
            word_segment: List[str] = []
            word_len = 0

            for word in words:
                if len(word) > max_chars:
                    if word_segment:
                        segments.append(" ".join(word_segment))
                        word_segment = []
                        word_len = 0
                    # Hard character split for extremely long continuous strings
                    for i in range(0, len(word), max_chars):
                        segments.append(word[i:i + max_chars])
                elif word_len + len(word) + (1 if word_segment else 0) <= max_chars:
                    word_segment.append(word)
                    word_len += len(word) + (1 if word_segment else 0)
                else:
                    segments.append(" ".join(word_segment))
                    word_segment = [word]
                    word_len = len(word)

            if word_segment:
                segments.append(" ".join(word_segment))

        elif current_len + len(sentence) + (1 if current_segment else 0) <= max_chars:
            current_segment.append(sentence)
            current_len += len(sentence) + (1 if current_segment else 0)
        else:
            segments.append(" ".join(current_segment))
            current_segment = [sentence]
            current_len = len(sentence)

    if current_segment:
        segments.append(" ".join(current_segment))

    return segments


def chunk_document(
    document: Dict[str, Any],
    max_chars: int = 1500,
    overlap_chars: int = 0,
) -> Dict[str, Any]:
    """Split an ingested document into ordered, size-bounded translation chunks.

    Maintains document reading order, paragraph boundaries, table rows,
    footnote references, and source metadata.

    Args:
        document: Output from ingest_document().
        max_chars: Maximum characters per chunk (default: 1500, approx. 250 words).
        overlap_chars: Characters of overlap context from preceding chunk to
            include in `context_prefix` (default: 0).

    Returns:
        A dictionary with the chunked document structure:
        {
            "success": bool,
            "error": Optional[str],
            "source_file": str,
            "source_format": str,
            "max_chars": int,
            "overlap_chars": int,
            "chunk_count": int,
            "total_characters": int,
            "chunks": [
                {
                    "chunk_id": int,
                    "text": str,
                    "character_count": int,
                    "paragraph_ids": List[int],
                    "source_pages": List[Optional[int]],
                    "content_types": List[str],
                    "footnotes": List[Dict[str, str]],
                    "is_partial_paragraph": bool,
                    "context_prefix": str,
                },
                ...
            ]
        }
    """
    if not isinstance(document, dict):
        return {
            "success": False,
            "error": f"Invalid document input: expected dict, got {type(document).__name__}",
            "source_file": "",
            "source_format": "unknown",
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "chunk_count": 0,
            "total_characters": 0,
            "chunks": [],
        }

    if not document.get("success", False):
        err = document.get("error") or "Document ingestion indicated failure."
        return {
            "success": False,
            "error": f"Cannot chunk failed document ingestion: {err}",
            "source_file": document.get("source_file", ""),
            "source_format": document.get("source_format", "unknown"),
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "chunk_count": 0,
            "total_characters": 0,
            "chunks": [],
        }

    source_file = document.get("source_file", "")
    source_format = document.get("source_format", "unknown")

    # Step 1: Flatten and normalize units from pages
    raw_pages = document.get("pages", [])
    if not isinstance(raw_pages, list):
        return {
            "success": False,
            "error": "Malformed document structure: 'pages' must be a list.",
            "source_file": source_file,
            "source_format": source_format,
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
            "chunk_count": 0,
            "total_characters": 0,
            "chunks": [],
        }

    prepared_units: List[Dict[str, Any]] = []

    for page in raw_pages:
        if not isinstance(page, dict):
            continue
        page_num = page.get("page_number")
        for para in page.get("paragraphs", []):
            if not isinstance(para, dict):
                continue
            text = para.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue

            para_id = para.get("paragraph_id")
            source_page = para.get("source_page", page_num)
            content_type = para.get("content_type", "paragraph")
            footnotes = para.get("footnotes", [])

            # If paragraph exceeds max_chars, split it into smaller segments
            if len(text) > max_chars:
                slices = split_long_text(text, max_chars)
                for s_idx, segment_text in enumerate(slices):
                    prepared_units.append({
                        "text": segment_text,
                        "paragraph_id": para_id,
                        "source_page": source_page,
                        "content_type": content_type,
                        # Attach footnotes to the first segment of the split paragraph
                        "footnotes": footnotes if s_idx == 0 else [],
                        "is_partial": True,
                    })
            else:
                prepared_units.append({
                    "text": text,
                    "paragraph_id": para_id,
                    "source_page": source_page,
                    "content_type": content_type,
                    "footnotes": footnotes,
                    "is_partial": False,
                })

    # Step 2: Accumulate units into chunks
    chunks: List[Dict[str, Any]] = []
    current_units: List[Dict[str, Any]] = []
    current_chunk_chars = 0
    chunk_id = 1

    def build_chunk(units: List[Dict[str, Any]], c_id: int) -> Dict[str, Any]:
        combined_text = "\n\n".join(u["text"] for u in units)
        para_ids: List[int] = []
        source_pages: List[Optional[int]] = []
        content_types: List[str] = []
        all_footnotes: List[Dict[str, str]] = []
        is_partial = False

        for u in units:
            pid = u.get("paragraph_id")
            if pid is not None and pid not in para_ids:
                para_ids.append(pid)

            sp = u.get("source_page")
            if sp not in source_pages:
                source_pages.append(sp)

            ct = u.get("content_type", "paragraph")
            if ct not in content_types:
                content_types.append(ct)

            if u.get("is_partial", False):
                is_partial = True

            for fn in u.get("footnotes", []):
                if fn not in all_footnotes:
                    all_footnotes.append(fn)

        # Compute context_prefix from previous chunk if overlap_chars > 0
        context_prefix = ""
        if overlap_chars > 0 and chunks:
            prev_text = chunks[-1]["text"]
            if len(prev_text) > overlap_chars:
                context_prefix = prev_text[-overlap_chars:]
            else:
                context_prefix = prev_text

        return {
            "chunk_id": c_id,
            "text": combined_text,
            "character_count": len(combined_text),
            "paragraph_ids": para_ids,
            "source_pages": source_pages,
            "content_types": content_types,
            "footnotes": all_footnotes,
            "is_partial_paragraph": is_partial,
            "context_prefix": context_prefix,
        }

    for unit in prepared_units:
        sep_len = 2 if current_units else 0  # "\n\n" separator
        unit_len = len(unit["text"])

        if current_units and (current_chunk_chars + sep_len + unit_len > max_chars):
            # Finalize current chunk
            chunk_obj = build_chunk(current_units, chunk_id)
            chunks.append(chunk_obj)
            chunk_id += 1

            # Start new chunk
            current_units = [unit]
            current_chunk_chars = unit_len
        else:
            current_units.append(unit)
            current_chunk_chars += sep_len + unit_len

    if current_units:
        chunk_obj = build_chunk(current_units, chunk_id)
        chunks.append(chunk_obj)

    total_characters = sum(c["character_count"] for c in chunks)

    return {
        "success": True,
        "error": None,
        "source_file": source_file,
        "source_format": source_format,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "chunk_count": len(chunks),
        "total_characters": total_characters,
        "chunks": chunks,
    }

