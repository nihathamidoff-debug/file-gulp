"""Modern Animated Streamlit Web App for Academic Document Translation.

Features:
- Completely clean, modern, animated UI with minimal text and zero jargon.
- Live elapsed timer and estimated duration calculated from document chunks.
- Resilient rate-limiting and model fallback handling with polite user feedback.
- Developer errors and full stack traces logged directly to terminal.
- Single-click DOCX download with side-by-side or translated-only options.
"""

import os
import sys
import time
import tempfile
import traceback
from typing import Any, Callable, Dict, Optional
import streamlit as st

# Load environment variables (.env)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.document_ingestion import ingest_document
from src.chunker import chunk_document
from src.translator import (
    translate_chunks,
    DEFAULT_MODEL,
    TranslationRateLimitExceeded,
    TranslationTimeoutError,
    ConnectionDroppedError,
)
from src.exporter import export_to_docx


def estimate_document_chunks(
    file_bytes: bytes,
    filename: str,
    max_chars: int = 1500,
    overlap_chars: int = 100,
) -> Optional[int]:
    """Ingest and chunk document in memory to calculate exact chunk count."""
    if not file_bytes:
        return None
    _, ext = os.path.splitext(filename)
    ext_lower = ext.lower()
    if ext_lower not in (".pdf", ".docx"):
        return None
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, f"temp{ext_lower}")
            with open(temp_path, "wb") as f:
                f.write(file_bytes)
            ingested = ingest_document(temp_path)
            if not ingested.get("success"):
                return None
            chunked = chunk_document(ingested, max_chars=max_chars, overlap_chars=overlap_chars)
            if not chunked.get("success"):
                return None
            return chunked.get("chunk_count", 0)
    except Exception:
        return None


def format_expected_time(chunk_count: int, rpm: int = 5) -> str:
    """Format expected processing time in natural Azerbaijani based on chunk count."""
    if chunk_count <= 0:
        return "10 saniyə"
    seconds_per_chunk = int(60 / max(1, rpm))
    est_seconds = max(10, chunk_count * seconds_per_chunk)
    mins = est_seconds // 60
    secs = est_seconds % 60
    if mins > 0:
        return f"~{mins} dəq {secs:02d} san ({chunk_count} hissə)"
    return f"~{secs} saniyə ({chunk_count} hissə)"


def process_document_pipeline(
    file_bytes: bytes,
    filename: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    max_chars: int = 1500,
    overlap_chars: int = 100,
    export_mode: str = "translated_only",
    translate_footnotes: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    timeout_seconds: Optional[int] = 600,
) -> Dict[str, Any]:
    """Execute the end-to-end translation and export pipeline on raw file bytes."""
    if not file_bytes:
        return {
            "success": False,
            "error": "Fayl boşdur.",
            "ingested_doc": None,
            "chunked_doc": None,
            "translated_doc": None,
            "docx_bytes": None,
            "output_filename": None,
        }

    _, ext = os.path.splitext(filename)
    ext_lower = ext.lower()
    if ext_lower not in (".pdf", ".docx"):
        return {
            "success": False,
            "error": f"Dəstəklənməyən format: '{ext}'. Yalnız .pdf və .docx dəstəklənir.",
            "ingested_doc": None,
            "chunked_doc": None,
            "translated_doc": None,
            "docx_bytes": None,
            "output_filename": None,
        }

    stem = os.path.splitext(filename)[0]
    out_filename = f"{stem}_az_{export_mode}.docx"
    model_to_use = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    with tempfile.TemporaryDirectory() as temp_dir:
        input_temp_path = os.path.join(temp_dir, f"input{ext_lower}")
        output_temp_path = os.path.join(temp_dir, out_filename)

        with open(input_temp_path, "wb") as f:
            f.write(file_bytes)

        # 1. Ingestion
        ingested_doc = ingest_document(input_temp_path)
        if not ingested_doc.get("success", False):
            err = ingested_doc.get("error") or "Sənəd oxunmadı."
            return {
                "success": False,
                "error": f"Oxunma xətası: {err}",
                "ingested_doc": ingested_doc,
                "chunked_doc": None,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }

        # 2. Chunking
        chunked_doc = chunk_document(
            ingested_doc, max_chars=max_chars, overlap_chars=overlap_chars
        )
        if not chunked_doc.get("success", False):
            err = chunked_doc.get("error") or "Hissələnmə xətası."
            return {
                "success": False,
                "error": f"Hissələnmə xətası: {err}",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }

        # 3. Translation with fallback chain and exception mapping
        try:
            translated_doc = translate_chunks(
                chunked_doc,
                api_key=api_key,
                model=model_to_use,
                translate_footnotes=translate_footnotes,
                progress_callback=progress_callback,
                timeout_seconds=timeout_seconds,
            )
        except TranslationTimeoutError as exc:
            print(f"[CONNECTION_TIMEOUT] Translation timeout exceeded: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "success": False,
                "error": "Sorğu vaxtı bitdi. Zəhmət olmasa daha kiçik fayl yükləyin və ya bir qədər sonra yenidən cəhd edin.",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }
        except TranslationRateLimitExceeded as exc:
            print(f"[RATE_LIMIT_EXCEEDED] Rate limit exceeded across models: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "success": False,
                "error": "Sistem hazırda məşğuldur (sorğu limiti). Zəhmət olmasa bir qədər sonra yenidən cəhd edin.",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }
        except ConnectionDroppedError as exc:
            print(f"[CONNECTION_DROPPED] Connection dropped across models: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "success": False,
                "error": "Şəbəkə bağlantısı kəsildi. İnternet bağlantınızı yoxlayın və yenidən cəhd edin.",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }
        except Exception as exc:
            print(f"[PIPELINE_ERROR] Translation failure: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "success": False,
                "error": f"Tərcümə xətası: {exc}",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": None,
                "docx_bytes": None,
                "output_filename": None,
            }

        if not translated_doc.get("success", False):
            err = translated_doc.get("error") or "Tərcümə uğursuz oldu."
            return {
                "success": False,
                "error": f"Tərcümə xətası: {err}",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": translated_doc,
                "docx_bytes": None,
                "output_filename": None,
            }

        # 4. Export to DOCX
        try:
            export_to_docx(
                translated_doc,
                output_temp_path,
                mode=export_mode,
                original_docx_path=input_temp_path if ext_lower == ".docx" else None,
            )
            with open(output_temp_path, "rb") as f:
                docx_bytes = f.read()
        except Exception as exc:
            print(f"[EXPORT_FAILED] DOCX export error: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "success": False,
                "error": f"DOCX ixrac xətası: {exc}",
                "ingested_doc": ingested_doc,
                "chunked_doc": chunked_doc,
                "translated_doc": translated_doc,
                "docx_bytes": None,
                "output_filename": None,
            }

    return {
        "success": True,
        "error": None,
        "ingested_doc": ingested_doc,
        "chunked_doc": chunked_doc,
        "translated_doc": translated_doc,
        "docx_bytes": docx_bytes,
        "output_filename": out_filename,
    }


CUSTOM_CSS = """
<style>
/* Smooth Modern Animations */
@keyframes floatGlow {
    0% { box-shadow: 0 0 10px rgba(99, 102, 241, 0.2); transform: translateY(0px); }
    50% { box-shadow: 0 0 25px rgba(99, 102, 241, 0.45); transform: translateY(-2px); }
    100% { box-shadow: 0 0 10px rgba(99, 102, 241, 0.2); transform: translateY(0px); }
}

@keyframes pulseSpinner {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Hero Box */
.hero-box {
    text-align: center;
    padding: 18px 10px 14px 10px;
    animation: fadeInUp 0.5s ease-out;
}

.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
    letter-spacing: -0.5px;
}

.subtitle-badge {
    display: inline-block;
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.3);
    color: #818cf8;
    padding: 5px 16px;
    border-radius: 20px;
    font-size: 0.88rem;
    font-weight: 600;
    margin-top: 4px;
    margin-bottom: 12px;
}

/* Glass Card */
.glass-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 16px;
    transition: all 0.3s ease;
    animation: fadeInUp 0.4s ease-out;
}

.glass-card:hover {
    border-color: rgba(99, 102, 241, 0.35);
}

/* Timer Badge */
.timer-badge {
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.3);
    color: #c7d2fe;
    padding: 10px 18px;
    border-radius: 12px;
    font-size: 0.95rem;
    margin-top: 10px;
    margin-bottom: 14px;
    animation: floatGlow 3s infinite ease-in-out;
}

/* Processing Spinner Box */
.processing-card {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    background: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 12px;
    padding: 16px;
    color: #e0e7ff;
    font-weight: 500;
    margin-bottom: 14px;
}

.pulse-spinner {
    width: 20px;
    height: 20px;
    border: 3px solid rgba(99, 102, 241, 0.3);
    border-top: 3px solid #818cf8;
    border-radius: 50%;
    animation: pulseSpinner 0.8s linear infinite;
}

/* Primary Action Buttons */
div.stButton > button:first-child {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 12px 28px !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
}

div.stButton > button:first-child:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.55) !important;
}

/* Download Button */
div.stDownloadButton > button:first-child {
    background: linear-gradient(135deg, #10b981, #059669) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 12px 28px !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4) !important;
    transition: all 0.25s ease !important;
}

div.stDownloadButton > button:first-child:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(16, 185, 129, 0.6) !important;
}
</style>
"""


def main():
    st.set_page_config(
        page_title="Sənəd Tərcüməçisi",
        page_icon="⚡",
        layout="centered",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Hero Header - Clean, no jargon
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">⚡ Sənəd Tərcüməçisi</div>
            <div class="subtitle-badge">Akademik və Rəsmi Sənədlər</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # API key check from .env
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()

    # Sidebar: Clean & minimal, zero jargon
    with st.sidebar:
        st.subheader("⚙️ Tənzimləmələr")
        if env_key:
            st.success("✅ Tərcümə xidməti aktivdir")
            api_key = env_key
        else:
            api_key = st.text_input("Giriş açarı", type="password")

        export_mode = st.radio(
            "İxrac formatı",
            options=["translated_only", "side_by_side"],
            format_func=lambda m: "🇦🇿 Yalnız tərcümə" if m == "translated_only" else "⚖️ Orijinal və tərcümə",
        )

    # Upload Zone
    uploaded_file = st.file_uploader(
        "Sənədi bura əlavə edin (PDF və ya DOCX)",
        type=["pdf", "docx"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_kb = len(file_bytes) / 1024.0

        # Calculate chunk count and estimated duration
        chunk_count = estimate_document_chunks(file_bytes, uploaded_file.name)
        est_text = format_expected_time(chunk_count) if chunk_count else "hesablanır..."

        col_a, col_b = st.columns([3, 1])
        with col_a:
            st.markdown(f"📄 **{uploaded_file.name}**")
        with col_b:
            st.markdown(f"`{file_kb:.0f} KB`")

        if chunk_count:
            st.markdown(
                f"<div style='font-size:0.9rem; color:#a5b4fc; margin-bottom:12px;'>"
                f"⏱️ <b>Təxmini müddət:</b> {est_text}</div>",
                unsafe_allow_html=True,
            )

        if st.button("Tərcümə et ⚡", use_container_width=True):
            if not api_key:
                st.error("Giriş açarı tapılmadı. Zəhmət olmasa `.env` faylını yoxlayın.")
                return

            status_placeholder = st.empty()
            progress_bar = st.progress(0.0)
            timer_placeholder = st.empty()

            start_time = time.time()

            def update_progress(current: int, total: int, msg: str):
                pct = min(1.0, current / max(1, total))
                progress_bar.progress(pct)
                elapsed = int(time.time() - start_time)
                el_min = elapsed // 60
                el_sec = elapsed % 60
                timer_placeholder.markdown(
                    f"<div class='timer-badge'>⏱️ Keçən vaxt: <b>{el_min:02d}:{el_sec:02d}</b> &nbsp;|&nbsp; "
                    f"Təxmini: <b>{est_text}</b> &nbsp;|&nbsp; Hissə {current}/{total}</div>",
                    unsafe_allow_html=True,
                )

            with status_placeholder.container():
                st.markdown(
                    "<div class='processing-card'><div class='pulse-spinner'></div> Sənəd tərcümə olunur, zəhmət olmasa gözləyin...</div>",
                    unsafe_allow_html=True,
                )

            res = process_document_pipeline(
                file_bytes=file_bytes,
                filename=uploaded_file.name,
                api_key=api_key,
                export_mode=export_mode,
                progress_callback=update_progress,
                timeout_seconds=600,
            )

            status_placeholder.empty()
            progress_bar.empty()
            timer_placeholder.empty()

            if not res["success"]:
                st.error(res["error"])
                return

            st.session_state["result"] = res
            st.session_state["export_mode"] = export_mode
            st.rerun()

    # Download & Quick Preview
    if "result" in st.session_state:
        res = st.session_state["result"]
        trans_doc = res.get("translated_doc") or {}
        total = trans_doc.get("chunk_count", 0)
        succ = trans_doc.get("translated_chunk_count", 0)

        st.markdown("<hr style='margin: 18px 0; opacity: 0.1;'>", unsafe_allow_html=True)
        st.success(f"🎉 Tərcümə tamamlandı ({succ}/{total} hissə)")

        st.download_button(
            label="📥 DOCX Sənədi Yüklə",
            data=res["docx_bytes"],
            file_name=res["output_filename"],
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )

        with st.expander("👁️ Mətnə baxış"):
            chunks = trans_doc.get("chunks", [])
            for c in chunks:
                if st.session_state.get("export_mode") == "side_by_side":
                    st.caption(f"Hissə #{c.get('chunk_id')}")
                    st.text(f"[Orijinal]: {c.get('text')}")
                    st.text(f"[Tərcümə]:  {c.get('translated_text')}")
                    st.markdown("---")
                else:
                    st.write(c.get("translated_text") or c.get("text"))


if __name__ == "__main__":
    main()
