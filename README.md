# Academic PDF Translator

An academic PDF translator focused on producing accurate, natural Azerbaijani translations of legal and academic documents.

## PDF Text Extraction (Step 2)

The PDF parser module (`src/pdf_parser.py`) extracts text page-by-page from text-based PDF documents while preserving page boundaries and original page ordering.

### Current Limitation
- **Scanned PDFs**: Scanned or image-based PDFs require Optical Character Recognition (OCR), which is not yet implemented. Pages containing purely scanned images will be reported as having no extractable text.

## Structured Content Preparation (Step 3)

The content preparation module (`src/content_preparation.py`) takes the structured dictionary output from the PDF parser and prepares it for translation pipelines:
- **Paragraph Segmentation**: Segments extracted page text using blank lines (`\n\s*\n`) as conservative paragraph separators.
- **Documented Fallback**: If a page contains text without blank lines, the text is treated as a continuous paragraph block rather than being fragmented sentence-by-sentence.
- **Provenance & Order**: Assigns stable, sequential paragraph IDs (`paragraph_id`) across the document while preserving page numbers and source page references (`source_page`).
- **Safety**: Rejects failed extractions, validates input structures, and ensures non-empty text is preserved.

## Unified Document Ingestion (PDF & DOCX)

The document ingestion layer (`src/document_ingestion.py`) provides unified format dispatching:
- **Format Routing**: Automatically routes `.pdf` files to the PDF parser and `.docx` files to the DOCX parser (`src/docx_parser.py`).
- **Common Structured Representation**: Both formats output an identical dictionary structure with document metadata, sequential paragraph IDs, original text, and source provenance.
- **DOCX Tables & Footnotes**:
  - Tables are parsed in exact document reading order between surrounding paragraphs, with cell contents cleanly preserved row by row.
  - Footnote definitions from `word/footnotes.xml` are parsed and associated directly with their referencing paragraphs and exposed in the document metadata.
- **DOCX Limitations**: DOCX documents are flow-based without pre-rendered page boundaries (`page_count` is `None`). Floating text boxes, comments, and tracked changes are not extracted.

## Web Server & Authentication System

FileGulp includes a modern web server (`server.py`) and UI (`filegulp_ui.html`) with real, database-backed authentication:
- **Authentication Providers**: Google Sign-In (OAuth 2.0 / Google Identity Services), Apple Sign-In, and Email/Password with PBKDF2-HMAC-SHA256 password hashing.
- **SQLite Database**: Persists user profiles (`users` table), active sessions with secure tokens (`sessions` table), and document translation history (`user_history` table) located at `data/filegulp.db`.
- **Run the Web Server**:
  ```bash
  python server.py
  ```
  Then navigate to `http://localhost:8000` in your web browser.

## Project Setup

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment:**
   - Windows:
     ```bash
     .\venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   - Web Server:
     ```bash
     python server.py
     ```
   - Streamlit interface:
     ```bash
     streamlit run streamlit_app.py
     ```
   - CLI foundation status check:
     ```bash
     python app.py
     ```

5. **Run the tests:**
   ```bash
   pytest
   ```


