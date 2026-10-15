# FileGulp — Academic Document Translator

FileGulp translates academic and legal PDF and DOCX documents into Azerbaijani. It extracts document structure, translates text in manageable chunks with Google Gemini, and exports the result as a downloadable DOCX file.

The project includes a Streamlit interface for translation and a separate web application with an account system and saved translation history.

## Features

- **PDF and DOCX ingestion** with a shared document representation and source-order tracking.
- **Structure-aware processing** that handles DOCX paragraphs and tables, with support for associating footnotes with their source paragraphs.
- **Chunked translation** with consistent legal terminology, configurable model fallback, rate limiting, and retry handling.
- **DOCX export** in translated-only or original-and-translation formats.
- **Two interfaces:** a lightweight Streamlit app and a FileGulp web UI served by Starlette.
- **Web accounts and history:** email/password registration and login, plus account-linked translation history in SQLite.
- **Automated tests** for document parsing, chunking, translation behavior, export, authentication, and web application flows.

## Requirements

- Python 3.11 or newer
- A Google Gemini API key to translate documents

## Quick start

Create and activate a virtual environment, then install the dependencies.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set the API key in your shell before starting the app:

```powershell
# Windows PowerShell
$env:GEMINI_API_KEY = "your-gemini-api-key"
```

```bash
# macOS / Linux
export GEMINI_API_KEY="your-gemini-api-key"
```

For local development, you can instead put `GEMINI_API_KEY=your-gemini-api-key` in a `.env` file in the project root. Keep `.env` private; it is excluded from Git.

## Run the application

### FileGulp web application

```bash
python server.py
```

Open [http://localhost:8000](http://localhost:8000). The web UI supports document translation, email/password accounts, and saved history for signed-in users.

### Streamlit application

```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. The API key can be supplied through `GEMINI_API_KEY` or entered in the app.

### Command-line document inspection

The CLI extracts and prints document text; it does not perform translation.

```bash
python app.py samples/sample.pdf
python app.py samples/sample.docx
```

## Run tests

```bash
python -m pytest
```

The test suite uses mocked translation calls where appropriate; running tests should not require a live Gemini API key.

## Project layout

```text
.
├── app.py                  # CLI document-ingestion entry point
├── filegulp_ui.html        # FileGulp browser interface
├── server.py               # Starlette web server and API routes
├── streamlit_app.py        # Streamlit translation interface and pipeline
├── src/
│   ├── auth.py             # Authentication and account-history handlers
│   ├── chunker.py          # Text chunking for translation
│   ├── content_preparation.py
│   ├── database.py         # SQLite account and history storage
│   ├── document_ingestion.py
│   ├── docx_parser.py
│   ├── exporter.py         # Translated DOCX generation
│   ├── pdf_parser.py
│   └── translator.py       # Gemini translation and resilience logic
├── samples/                # Example PDF/DOCX documents
└── tests/                  # Automated tests
```

## Limitations

- **Scanned PDFs:** OCR is not implemented. Image-only pages do not contain extractable text and cannot currently be translated.
- **DOCX pagination:** DOCX files are flow-based, so page boundaries are not available from document ingestion.
- **DOCX features:** Floating text boxes, comments, and tracked changes are not extracted.
- **Translation quality:** Review translations—especially legal or other high-stakes material—before relying on them.
- **Credentials and documents:** Keep API keys private and only upload documents you are authorized to process.

## Deployment

A `Dockerfile` is provided for containerized deployment. It starts the Starlette web application on port `7860`. Configure `GEMINI_API_KEY` in the deployment environment; do not bake secrets into the image.
