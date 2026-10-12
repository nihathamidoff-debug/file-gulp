# Academic PDF Translator — Project Handoff

> Generated: 2026-10-10. Continue from this document. Do NOT redo completed work.

---

## Project Goal

Build a low-cost academic document translator that converts PDF and DOCX files
into formal, natural Azerbaijani using the Google Gemini API.
Target documents: German and English legal/academic texts (e.g., civil law papers).

Pipeline:

```
PDF / DOCX
   └─► ingest_document()        [src/document_ingestion.py]
          └─► chunk_document()  [src/chunker.py]
                 └─► translate_chunks()  [src/translator.py] (5 RPM, Gemini 3.8 Flash ➔ 3.7 ➔ 3.6 cascade)
                        └─► export_to_docx()    [src/exporter.py]
                               └─► Web UI (Streamlit)  [streamlit_app.py] (Clean, Animated, Zero Jargon)
```

---

## Repository File Structure

```
pdftranslator/
├── streamlit_app.py                Clean, animated Streamlit web interface (live timer, estimator, polite error handling)
├── app.py                          CLI entry point (ingestion display, UTF-8 stdout)
├── requirements.txt                All dependencies (including streamlit, google-genai, python-docx, PyMuPDF)
├── README.md                       Project overview
├── .gitignore                      Excludes venv/, .env, __pycache__, .pytest_cache
├── .env                            Local API key (ignored by Git, never committed)
├── .env.example                    Template — copy to .env and fill key
├── HANDOFF.md                      This handoff document
│
├── src/
│   ├── __init__.py
│   ├── pdf_parser.py               extract_text_from_pdf() → {success, pages[]}
│   ├── content_preparation.py      prepare_extracted_content() — paragraph splitter
│   ├── docx_parser.py              extract_text_from_docx() — paragraphs+tables+footnotes
│   ├── document_ingestion.py       ingest_document() — routes .pdf/.docx → unified schema
│   ├── chunker.py                  chunk_document() + split_long_text()
│   ├── translator.py               translate_chunks() — sliding-window 5 RPM, 3.8 ➔ 3.7 ➔ 3.6 cascade, WinError 10054 resilience
│   └── exporter.py                 export_to_docx() — DOCX generation (translated_only & side_by_side)
│
├── tests/
│   ├── test_project.py             1 test — Step 1 foundation baseline
│   ├── test_pdf_parser.py          7 tests — PDF extraction + Azerbaijani regression
│   ├── test_content_preparation.py 15 tests — paragraph splitting, error handling
│   ├── test_document_ingestion.py  10 tests — DOCX tables, footnotes, format routing
│   ├── test_chunker.py             12 tests — chunking logic, overlap, long text
│   ├── test_translator.py          20 tests — mocked Gemini API, rate limits, 3.8 -> 3.7 -> 3.6 cascade, WinError 10054, timeouts
│   ├── test_exporter.py            17 tests — DOCX export, ordering, modes, tables, endnotes
│   └── test_web_app.py             13 tests — Streamlit pipeline validation, chunk estimator, timer formatting, exception mapping
│
└── samples/
    ├── sample.pdf                  2-page Azerbaijani test PDF (Segoe UI font)
    ├── sample.docx                 3-paragraph Azerbaijani DOCX
    ├── generate_sample.py          Reproducibly generates both sample files
    └── .gitkeep
```

---

## Environment

- **OS:** Windows 10/11, PowerShell
- **Python:** 3.12.7 (Anaconda), virtual environment at `.\venv\`
- **Activate venv:** `.\venv\Scripts\Activate.ps1`
- **Run Python:** `.\venv\Scripts\python`
- **Run pytest:** `.\venv\Scripts\python -m pytest tests/ -v`
- **Run Streamlit:** `.\venv\Scripts\streamlit run streamlit_app.py`
- **Font used for sample PDFs:** `C:/Windows/Fonts/segoeui.ttf` (Segoe UI)
  - ⚠️ Arial maps `ə` (U+0259) to Cyrillic `ə` (U+04D9) — avoid Arial for PDF generation.

---

## Dependencies (requirements.txt)

```
pytest==8.3.3
PyMuPDF==1.24.11
python-docx==1.1.2
google-genai==2.29.0
python-dotenv==1.2.4
streamlit==1.65.0
```

---

## Reliability, Rate Limiting & Error Handling Architecture

### 1. Sliding-Window Rate Limiter
- Enforces strict 5 requests per minute per model (`_enforce_rate_limit(model)`).
- Automatically bypassed during pytest runs (`PYTEST_CURRENT_TEST` env var) unless `GEMINI_RPM` is explicitly configured.

### 2. Model Fallback Cascade
If rate limits (`429`, `ResourceExhausted`) or network timeouts occur on the current model, the pipeline automatically falls back in order:
1. `gemini-3.8-flash` (Primary, default)
2. `gemini-3.7-flash` (First fallback on limit)
3. `gemini-3.6-flash` (Second fallback on limit)

### 3. Socket & Network Drop Resilience (`WinError 10054`)
- Catches socket resets (`[WinError 10054]`, `ConnectionResetError`, `RemoteDisconnected`).
- Categorized as `CONNECTION_DROPPED`, triggering exponential backoff retry on the current model before cascading to the next fallback model.

### 4. Custom Structured Exceptions
- `TranslationRateLimitExceeded`: Raised when all models in the cascade exceed rate/quota limits.
- `ConnectionDroppedError`: Raised when network connection drops across all models.
- `TranslationTimeoutError`: Raised when the overall translation job exceeds `timeout_seconds`.

### 5. Categorized Developer Terminal Logging
All failures print clean, structured bracket tags to `sys.stderr` while preserving full tracebacks via `traceback.print_exc(file=sys.stderr)`:
- `[RATE_LIMIT_EXCEEDED]`
- `[MODEL_FALLBACK_TRIGGERED]`
- `[CONNECTION_TIMEOUT]`
- `[CONNECTION_DROPPED]`
- `[ALL_MODELS_EXHAUSTED]`
- `[CHUNK_TRANSLATION_FAILED]`

---

## Streamlit UI Highlights (`streamlit_app.py`)

- **Zero Technical Jargon:** No mentions of "Gemini", "AI", "LLM", or raw model versions. Clean, professional presentation titled `⚡ Sənəd Tərcüməçisi`.
- **Pre-Execution Estimator:** Calculates exact chunk count instantly from file bytes and computes expected duration: `⏱️ Təxmini müddət: ~1 dəq 12 san (6 hissə)`.
- **Live Elapsed Timer & Progress:** Animated progress bar with live timer badge during processing: `⏱️ Keçən vaxt: 00:14 | Təxmini: ~01:12 | Hissə 2/6`.
- **Polite Azerbaijani Error Handling:** If timeout or network failure occurs, the UI presents polite, clear Azerbaijani guidance (e.g. `Sorğu vaxtı bitdi. Zəhmət olmasa daha kiçik fayl yükləyin və ya bir qədər sonra yenidən cəhd edin.`) instead of raw stack traces.
- **One-Click Download:** Sleek green download button for `.docx` export in `translated_only` or `side_by_side` format with quick text preview.

---

## Verified Commands

### 1. Launch the Local Web UI
```powershell
.\venv\Scripts\streamlit run streamlit_app.py
```
Open in browser at: `http://localhost:8501`

### 2. Run All Automated Tests (95 tests, all passing, 0 live API calls)
```powershell
.\venv\Scripts\python -m pytest tests/ -v
```

---

## Latest Test Results

```
95 passed, 5 warnings in 5.85s
```

| Test File | Tests | Status |
|---|---|---|
| `test_project.py` | 1 | ✅ All pass |
| `test_pdf_parser.py` | 7 | ✅ All pass |
| `test_content_preparation.py` | 15 | ✅ All pass |
| `test_document_ingestion.py` | 10 | ✅ All pass |
| `test_chunker.py` | 12 | ✅ All pass |
| `test_translator.py` | 20 | ✅ All pass (3.8 ➔ 3.7 fallback, rate limit exhaustion, WinError 10054, timeouts, callbacks) |
| `test_exporter.py` | 17 | ✅ All pass (translated_only & side_by_side, table reconstruction, endnotes) |
| `test_web_app.py` | 13 | ✅ All pass (pipeline runs, chunk estimator, timer formatting, timeout/error handling) |
| **Total** | **95** | ✅ All pass |

---

## Ready-to-Copy Prompt for Next AI Agent

```
Continue the existing `pdftranslator` project using `HANDOFF.md` as the project handoff. Do NOT restart or redo completed work.

Project root: c:\Users\ACER\Downloads\c++\.vscode\pdftranslator\
Virtual environment: .\venv\ (Python 3.12.7)
Run tests: .\venv\Scripts\python -m pytest tests/ -v
Current test count: 95 tests, all passing.
Run Streamlit web app: .\venv\Scripts\streamlit run streamlit_app.py

COMPLETED:
- PDF + DOCX ingestion: src/document_ingestion.py, src/pdf_parser.py, src/docx_parser.py
- Text chunking: src/chunker.py
- Gemini AI translation: src/translator.py (5 RPM rate limiting, Gemini 3.8 Flash ➔ 3.7 ➔ 3.6 fallback, WinError 10054 resilience, custom exceptions, developer terminal logging)
- DOCX export: src/exporter.py (export_to_docx supporting translated_only and side_by_side)
- Clean, animated Streamlit Web App: streamlit_app.py (live timer, chunk estimator, zero jargon, polite Azerbaijani error messages)
- 95 unit tests in tests/ directory (all passing in under 6 seconds with 0 live API calls)
```
