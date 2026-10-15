"""FileGulp Web Server — connects the modern glassmorphism UI directly to the
real document parsing, translation, and DOCX generation pipeline.
"""

import os
import sys
import uuid
import time
import asyncio
from typing import Dict, Tuple
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, Response, JSONResponse, StreamingResponse
from starlette.routing import Route
from starlette.requests import Request
import uvicorn
from dotenv import load_dotenv

# Load environment variables (.env)
load_dotenv()

# Import the existing processing pipeline
from streamlit_app import process_document_pipeline

# Import database and authentication handlers
from src.database import init_db, add_user_history_entry
from src.auth import (
    get_authenticated_user,
    handle_auth_config,
    handle_auth_me,
    handle_auth_google,
    handle_auth_apple,
    handle_auth_register,
    handle_auth_login,
    handle_auth_logout,
    handle_auth_update_name,
    handle_user_history_get,
    handle_user_history_clear,
)

# Initialize database
init_db()

# In-memory storage for completed translated files ready for download
# job_id -> (docx_bytes, output_filename, timestamp)
DOWNLOAD_CACHE: Dict[str, Tuple[bytes, str, float]] = {}


def format_seconds(seconds: float) -> str:
    """Format seconds into M:SS."""
    s = int(seconds)
    m = s // 60
    sec = s % 60
    return f"{m}:{sec:02d}"


async def serve_index(request: Request):
    """Serve the FileGulp HTML user interface."""
    html_path = os.path.join(os.path.dirname(__file__), "filegulp_ui.html")
    if not os.path.exists(html_path):
        return HTMLResponse("<h1>filegulp_ui.html tapılmadı.</h1>", status_code=404)
    with open(html_path, "r", encoding="utf-8") as f:
        content = f.read()
    return HTMLResponse(content)


MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


async def handle_alert_limit(request: Request):
    """Receive client-side limit alerts (e.g. huge file selected) and log immediately."""
    try:
        data = await request.json()
    except Exception:
        data = {}
    fname = data.get("filename", "Bilinmir")
    size_mb = data.get("size_mb", "Bilinmir")
    pages = data.get("pages", "Bilinmir")
    client_ip = request.client.host if request.client else "unknown"
    print(f"\n" + "="*70, file=sys.stderr)
    print(f"🚨 [LIMIT ALERT] BÖYÜK FAYL CƏHDİ AŞKARLANDI (Brauzerdən Bildiriş)!", file=sys.stderr)
    print(f"   Fayl adı      : {fname}", file=sys.stderr)
    print(f"   Həcm          : {size_mb} MB (Maksimum limit: 25 MB)", file=sys.stderr)
    print(f"   Təxmini səhifə: {pages} səhifə", file=sys.stderr)
    print(f"   İstifadəçi IP : {client_ip}", file=sys.stderr)
    print(f"   Tarix         : {time.strftime('%Y-%m-%d %H:%M:%S')}", file=sys.stderr)
    print("="*70 + "\n", file=sys.stderr)
    return JSONResponse({"status": "alert_logged"})


async def handle_translate(request: Request):
    """Handle document translation stream via Server-Sent Events (SSE)."""
    form = await request.form()
    uploaded_file = form.get("file")

    if not uploaded_file:
        return JSONResponse({"error": "Fayl seçilməyib."}, status_code=400)

    filename = uploaded_file.filename
    file_bytes = await uploaded_file.read()

    # 25 MB Limit check
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        client_ip = request.client.host if request.client else "unknown"
        print(f"\n" + "="*70, file=sys.stderr)
        print(f"🚨 [LIMIT ALERT] BÖYÜK FAYL SERVERDƏ BLOKLANDI!", file=sys.stderr)
        print(f"   Fayl adı      : {filename}", file=sys.stderr)
        print(f"   Həcm          : {size_mb:.2f} MB (Maksimum icazə: 25 MB)", file=sys.stderr)
        print(f"   İstifadəçi IP : {client_ip}", file=sys.stderr)
        print(f"   Tarix         : {time.strftime('%Y-%m-%d %H:%M:%S')}", file=sys.stderr)
        print("="*70 + "\n", file=sys.stderr)
        return JSONResponse(
            {"error": f"Fayl çox böyükdür ({size_mb:.1f} MB). Maksimum icazə verilən həcm 25 MB-dır."},
            status_code=400,
        )

    job_id = str(uuid.uuid4())
    start_time = time.time()

    async def event_generator():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def progress_callback(chunk_idx: int, total_chunks: int, chunk_text: str):
            """Sync callback invoked per chunk by the translation engine."""
            now = time.time()
            elapsed = now - start_time
            total_chunks_safe = max(1, total_chunks)
            pct = min(98, max(5, int((chunk_idx / total_chunks_safe) * 100)))

            if pct > 0:
                est_total = (elapsed / pct) * 100
                rem_sec = max(0, int(est_total - elapsed))
                rem_m = rem_sec // 60
                rem_s = rem_sec % 60
                rem_str = f"{rem_m} daq {rem_s} san" if rem_m > 0 else f"{rem_s} san"
            else:
                rem_str = "Hesablanır..."

            msg = {
                "type": "progress",
                "percent": pct,
                "chunk": chunk_idx,
                "total_chunks": total_chunks,
                "elapsed": format_seconds(elapsed),
                "total_estimated": format_seconds(elapsed + 30),
                "remaining": rem_str,
                "analysis_time": "0:15",
            }
            loop.call_soon_threadsafe(queue.put_nowait, msg)

        # Run pipeline in a separate thread to prevent blocking the event loop
        def run_sync_pipeline():
            resolved_key = (
                os.environ.get("GEMINI_API_KEY", "").strip().strip("'\"")
                or os.environ.get("GOOGLE_API_KEY", "").strip().strip("'\"")
                or os.environ.get("GEMINI_KEY", "").strip().strip("'\"")
                or os.environ.get("API_KEY", "").strip().strip("'\"")
            )
            if not resolved_key:
                for k, v in os.environ.items():
                    k_clean = k.strip().upper()
                    if k_clean in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY", "API_KEY"):
                        if v and v.strip():
                            resolved_key = v.strip().strip("'\"")
                            break
                    if k_clean.startswith("GEMINI_API_KEY="):
                        parts = k.strip().split("=", 1)
                        if len(parts) == 2 and parts[1].strip():
                            resolved_key = parts[1].strip().strip("'\"")
                            break

            return process_document_pipeline(
                file_bytes=file_bytes,
                filename=filename,
                api_key=resolved_key or None,
                progress_callback=progress_callback,
            )

        task = asyncio.create_task(asyncio.to_thread(run_sync_pipeline))

        # Initial event: upload received
        initial_msg = {
            "type": "progress",
            "percent": 8,
            "chunk": 0,
            "total_chunks": 1,
            "elapsed": "0:02",
            "total_estimated": "1:00",
            "remaining": "58 san",
            "analysis_time": "0:05",
        }
        yield f"data: {json_dumps(initial_msg)}\n\n"

        while not task.done():
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=0.6)
                yield f"data: {json_dumps(msg)}\n\n"
            except asyncio.TimeoutError:
                pass

        # Pipeline finished
        result = await task
        if result.get("success"):
            docx_bytes = result.get("docx_bytes")
            out_filename = result.get("output_filename") or f"{os.path.splitext(filename)[0]}_az.docx"
            DOWNLOAD_CACHE[job_id] = (docx_bytes, out_filename, time.time())

            # Extract preview text from translated_doc
            translated_doc = result.get("translated_doc") or {}
            chunks = translated_doc.get("chunks") or []
            preview_paragraphs = [c.get("translated_text", "") for c in chunks if c.get("translated_text")]
            preview_text = "\n\n".join(preview_paragraphs) if preview_paragraphs else ""

            # Record to database if user is logged in
            auth_user = get_authenticated_user(request)
            if auth_user:
                try:
                    add_user_history_entry(
                        user_id=auth_user["id"],
                        filename=out_filename,
                        pages=len(chunks) if chunks else 1,
                        size_bytes=len(file_bytes),
                        download_url=f"/api/download/{job_id}",
                        preview_text=preview_text[:500] if preview_text else "",
                    )
                except Exception as db_err:
                    print(f"User history DB save failed: {db_err}", file=sys.stderr)

            complete_msg = {
                "type": "complete",
                "filename": out_filename,
                "download_url": f"/api/download/{job_id}",
                "preview_text": preview_text,
            }
            yield f"data: {json_dumps(complete_msg)}\n\n"
        else:
            err_msg = {
                "type": "error",
                "error": result.get("error") or "Tərcümə zamanı xəta baş verdi.",
            }
            yield f"data: {json_dumps(err_msg)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def json_dumps(obj: dict) -> str:
    """Helper to dump JSON string."""
    import json
    return json.dumps(obj, ensure_ascii=False)


async def handle_download(request: Request):
    """Download the completed DOCX file."""
    job_id = request.path_params.get("job_id")
    file_info = DOWNLOAD_CACHE.get(job_id)

    if not file_info or not file_info[0]:
        return HTMLResponse("<h3>Fayl tapılmadı və ya müddəti bitib.</h3>", status_code=404)

    docx_bytes, filename, _ = file_info
    return Response(
        docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Clean up files older than 2 hours from memory
def cleanup_old_files():
    now = time.time()
    for jid in list(DOWNLOAD_CACHE.keys()):
        if now - DOWNLOAD_CACHE[jid][2] > 7200:
            del DOWNLOAD_CACHE[jid]


routes = [
    Route("/", serve_index, methods=["GET"]),
    Route("/api/translate", handle_translate, methods=["POST"]),
    Route("/api/alert-limit", handle_alert_limit, methods=["POST"]),
    Route("/api/download/{job_id}", handle_download, methods=["GET"]),
    # Real Authentication & Database User Management
    Route("/api/auth/config", handle_auth_config, methods=["GET"]),
    Route("/api/auth/me", handle_auth_me, methods=["GET"]),
    Route("/api/auth/google", handle_auth_google, methods=["POST"]),
    Route("/api/auth/apple", handle_auth_apple, methods=["POST"]),
    Route("/api/auth/register", handle_auth_register, methods=["POST"]),
    Route("/api/auth/login", handle_auth_login, methods=["POST"]),
    Route("/api/auth/logout", handle_auth_logout, methods=["POST"]),
    Route("/api/auth/update-name", handle_auth_update_name, methods=["POST"]),
    # User Database History
    Route("/api/user/history", handle_user_history_get, methods=["GET"]),
    Route("/api/user/history/clear", handle_user_history_clear, methods=["POST", "DELETE"]),
]

app = Starlette(debug=False, routes=routes)

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    print(f"\n=======================================================")
    print(f"🚀 FileGulp Server Başladılır!")
    print(f"🌐 Vebsayta daxil olmaq üçün link: http://{host}:{port}")
    print(f"=======================================================\n")
    uvicorn.run(app, host=host, port=port, log_level="info")
