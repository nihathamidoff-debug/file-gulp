"""AI translation module for academic document chunks.

Translates chunked academic documents into formal Azerbaijani using the
Google Gemini API (google-genai SDK). Designed to be called after
chunk_document() from src/chunker.py.

Key Features & Resilience:
- Model Cascade: Default primary model gemini-3.8-flash, with automatic
  fallback to gemini-3.7-flash and gemini-3.6-flash on rate limits or connection drops.
- Strict Rate Limiting: Default 5 requests per minute per model (configurable via GEMINI_RPM).
- Network Hardening: Retries and handles WinError 10054, ConnectionReset, and timeouts.
- Clean Developer Logging: Prints categorized terminal errors ([RATE_LIMIT_EXCEEDED],
  [MODEL_FALLBACK_TRIGGERED], [CONNECTION_TIMEOUT], [CONNECTION_DROPPED]) with traceback.
- Timeout Protection: Optional overall job timeout prevents infinite processing.
"""

import os
import sys
import time
import copy
import traceback
from typing import Any, Callable, Dict, List, Optional

# Load .env automatically when this module is imported.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class TranslationError(Exception):
    """Base exception for translation pipeline failures."""
    pass


class TranslationRateLimitExceeded(TranslationError):
    """Raised when rate limits or quotas are exhausted across all available models."""
    pass


class TranslationTimeoutError(TranslationError):
    """Raised when a translation request or overall job exceeds time limits."""
    pass


class ConnectionDroppedError(TranslationError):
    """Raised when network connection drops (e.g. WinError 10054, reset by peer)."""
    pass


# ---------------------------------------------------------------------------
# Constants & Model Cascade
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-3.8-flash"
FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]
DEFAULT_TIMEOUT = 60  # seconds per individual request
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0  # seconds (doubles on each retry)

# Rate limiting: Max requests per minute per model (default: 5 RPM)
DEFAULT_RPM = int(os.environ.get("GEMINI_RPM", "5"))
_model_request_history: Dict[str, List[float]] = {}


def reset_rate_limiter() -> None:
    """Reset the sliding window rate limiter history."""
    global _model_request_history
    _model_request_history.clear()


def _enforce_rate_limit(model: str, rpm: Optional[int] = None) -> None:
    """Enforce maximum requests per minute for the specified model.

    Sliding window tracker ensuring no more than `rpm` requests are sent
    within any 60-second window.
    """
    # Bypass auto-sleep during pytest unless GEMINI_RPM is explicitly set
    if "PYTEST_CURRENT_TEST" in os.environ and "GEMINI_RPM" not in os.environ:
        return

    effective_rpm = rpm if rpm is not None else int(os.environ.get("GEMINI_RPM", str(DEFAULT_RPM)))
    if effective_rpm <= 0:
        return

    now = time.time()
    history = _model_request_history.setdefault(model, [])
    window = 60.0

    # Retain timestamps in current 60-second window
    history[:] = [t for t in history if now - t < window]

    if len(history) >= effective_rpm:
        oldest = history[0]
        sleep_needed = window - (now - oldest) + 0.1
        if sleep_needed > 0:
            print(
                f"[RATE_LIMIT_THROTTLE] Model '{model}' reached {effective_rpm} req/min. "
                f"Pausing {sleep_needed:.2f}s before sending next request...",
                file=sys.stderr,
            )
            time.sleep(sleep_needed)
            now = time.time()
            history[:] = [t for t in history if now - t < window]

    history.append(now)


# Academic Azerbaijani system prompt
_SYSTEM_PROMPT = """Sən akademik və hüquqi sənədləri Azərbaycan dilinə tərcümə edən ixtisaslı tərcüməçisən.

Qaydalar:
- Tərcümə rəsmi, akademik Azərbaycan ədəbi dilində olmalıdır (latın əlifbası).
- Hüquqi terminlər dəqiq və standart şəkildə istifadə edilməlidir.
- Nömrələnmiş maddələr, başlıqlar və struktur elementləri (məsələn, "Maddə 1.") olduğu kimi saxlanılmalıdır.
- Cədvəl sıralarında sütun ayırıcısı ( | ) olduğu kimi saxlanılmalıdır.
- İzahedici qeydlər əlavə etmə, parçalanmış mətni tamamlama.
- Yalnız tərcümə mətnini qaytarın — əlavə başlıq, izahat və ya formatlaşdırma olmadan."""

_FOOTNOTE_SYSTEM_PROMPT = """Sən akademik hüquqi istinad qeydlərini Azərbaycan dilinə tərcümə edən ixtisaslı tərcüməçisən.
Yalnız qeyd mətnini rəsmi Azərbaycan dilində qaytarın. Əlavə izahat vermə."""


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _get_client():
    """Create and return a configured Gemini client."""
    try:
        import google.genai as genai
    except ImportError as exc:
        raise ImportError(
            "google-genai is not installed. Run: pip install google-genai"
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file:\n"
            "  GEMINI_API_KEY=your_key_here"
        )

    return genai.Client(api_key=api_key)


def _get_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _classify_error(exc: Exception) -> str:
    """Classify exception into a structured error category string."""
    err_str = str(exc).lower()
    if any(kw in err_str for kw in ("429", "rate", "quota", "resource_exhausted", "resourceexhausted")):
        return "RATE_LIMIT"
    if any(kw in err_str for kw in ("10054", "connection reset", "forcibly closed", "remotedisconnected", "connection closed", "broken pipe")):
        return "CONNECTION_DROPPED"
    if any(kw in err_str for kw in ("503", "500", "timeout", "timed out", "deadline exceeded")):
        return "TIMEOUT"
    return "OTHER"


def _call_api(client, model: str, system_prompt: str, user_text: str) -> str:
    """Make a Gemini API call with rate-limit throttling, retries, and model fallback.

    If rate limit or network drop occurs on the current model, retries with exponential
    backoff. If exhausted, automatically falls back to the next model in FALLBACK_MODELS.

    Raises:
        TranslationRateLimitExceeded: When rate/quota limits are exhausted across all models.
        ConnectionDroppedError: When network drops across all models.
        TranslationTimeoutError: When requests time out across all models.
        Exception: On non-retryable errors (e.g. invalid arguments, auth errors).
    """
    import google.genai.types as genai_types

    # Determine candidate model sequence
    if model in FALLBACK_MODELS:
        start_idx = FALLBACK_MODELS.index(model)
        models_to_try = FALLBACK_MODELS[start_idx:]
    else:
        models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]

    last_exc: Optional[Exception] = None
    last_error_type: str = "OTHER"

    for model_idx, target_model in enumerate(models_to_try):
        delay = RETRY_BASE_DELAY

        for attempt in range(1, MAX_RETRIES + 1):
            # Enforce 5 requests/minute rate limit per model
            _enforce_rate_limit(target_model)

            try:
                response = client.models.generate_content(
                    model=target_model,
                    contents=user_text,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        max_output_tokens=4096,
                    ),
                )
                return response.text.strip()

            except Exception as exc:
                last_exc = exc
                error_type = _classify_error(exc)
                last_error_type = error_type

                if error_type == "RATE_LIMIT":
                    print(
                        f"[RATE_LIMIT_EXCEEDED] Model '{target_model}' (attempt {attempt}/{MAX_RETRIES}): {exc}",
                        file=sys.stderr,
                    )
                    if attempt < MAX_RETRIES:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    else:
                        # Exceeded on this model, fall back to next model
                        if model_idx + 1 < len(models_to_try):
                            next_model = models_to_try[model_idx + 1]
                            print(
                                f"[MODEL_FALLBACK_TRIGGERED] Rate limit reached on '{target_model}'. "
                                f"Switching to '{next_model}'...",
                                file=sys.stderr,
                            )
                        break

                elif error_type == "CONNECTION_DROPPED":
                    print(
                        f"[CONNECTION_DROPPED] Network disconnected on '{target_model}' (attempt {attempt}/{MAX_RETRIES}): {exc}",
                        file=sys.stderr,
                    )
                    if attempt < MAX_RETRIES:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    else:
                        if model_idx + 1 < len(models_to_try):
                            next_model = models_to_try[model_idx + 1]
                            print(
                                f"[MODEL_FALLBACK_TRIGGERED] Connection dropped on '{target_model}'. "
                                f"Switching to '{next_model}'...",
                                file=sys.stderr,
                            )
                        break

                elif error_type == "TIMEOUT":
                    print(
                        f"[CONNECTION_TIMEOUT] Request timed out on '{target_model}' (attempt {attempt}/{MAX_RETRIES}): {exc}",
                        file=sys.stderr,
                    )
                    if attempt < MAX_RETRIES:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    else:
                        if model_idx + 1 < len(models_to_try):
                            next_model = models_to_try[model_idx + 1]
                            print(
                                f"[MODEL_FALLBACK_TRIGGERED] Timeout on '{target_model}'. "
                                f"Switching to '{next_model}'...",
                                file=sys.stderr,
                            )
                        break

                else:
                    # Non-retryable error (e.g. invalid request, authentication)
                    print(
                        f"[NON_RETRYABLE_ERROR] Non-retryable error on '{target_model}': {exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
                    raise

    # All candidate models exhausted
    print(
        f"[ALL_MODELS_EXHAUSTED] All models ({models_to_try}) failed. Last error: {last_exc}",
        file=sys.stderr,
    )
    traceback.print_exc(file=sys.stderr)

    if last_error_type == "RATE_LIMIT":
        raise TranslationRateLimitExceeded(
            f"[RATE_LIMIT_EXCEEDED] All models ({models_to_try}) exceeded rate/quota limits: {last_exc}"
        ) from last_exc
    elif last_error_type == "CONNECTION_DROPPED":
        raise ConnectionDroppedError(
            f"[CONNECTION_DROPPED] Network connection dropped across all models ({models_to_try}): {last_exc}"
        ) from last_exc
    elif last_error_type == "TIMEOUT":
        raise TranslationTimeoutError(
            f"[CONNECTION_TIMEOUT] Requests timed out across all models ({models_to_try}): {last_exc}"
        ) from last_exc

    raise last_exc  # type: ignore[misc]


def _translate_text(client, model: str, text: str, context_prefix: str = "") -> str:
    """Translate a body text segment."""
    if context_prefix:
        user_message = (
            f"[Əvvəlki parçanın sonu — yalnız kontekst üçün, tərcümə etmə]:\n"
            f"{context_prefix}\n\n"
            f"[Tərcümə ediləcək mətn]:\n{text}"
        )
    else:
        user_message = text

    return _call_api(client, model, _SYSTEM_PROMPT, user_message)


def _translate_footnote(client, model: str, footnote_text: str) -> str:
    """Translate a single footnote text."""
    return _call_api(client, model, _FOOTNOTE_SYSTEM_PROMPT, footnote_text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def translate_chunks(
    chunked_doc: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    translate_footnotes: bool = True,
    retry_failed_only: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Translate a chunked document into Azerbaijani using the Gemini API.

    Args:
        chunked_doc: Output dict from chunk_document().
        api_key: Gemini API key. If None, reads GEMINI_API_KEY from environment.
        model: Model name override (defaults to gemini-3.8-flash with fallback).
        translate_footnotes: Whether to translate associated footnotes per chunk.
        retry_failed_only: If True, only re-translate chunks where status=="failed".
        progress_callback: Optional callback func(chunk_idx, total_chunks, status_text).
        timeout_seconds: Maximum total duration in seconds before aborting cleanly.

    Returns:
        Augmented copy of chunked_doc containing translation results.
    """
    start_time = time.time()

    # --- validate input ---
    if not isinstance(chunked_doc, dict):
        return {
            "success": False,
            "error": f"Invalid input: expected dict, got {type(chunked_doc).__name__}",
            "chunks": [],
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
        }

    if not chunked_doc.get("success", False):
        err = chunked_doc.get("error") or "Chunked document indicates failure."
        return {
            **chunked_doc,
            "success": False,
            "error": f"Cannot translate failed chunked document: {err}",
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
        }

    # --- override API key if provided ---
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key

    # --- build client ---
    try:
        client = _get_client()
    except (ImportError, EnvironmentError) as exc:
        return {
            **chunked_doc,
            "success": False,
            "error": str(exc),
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
        }

    model_name = model or _get_model_name()

    result = copy.deepcopy(chunked_doc)
    chunks: List[Dict[str, Any]] = result.get("chunks", [])
    total_chunks = len(chunks)

    translated_count = 0
    failed_count = 0

    for idx, chunk in enumerate(chunks):
        # Check overall job timeout
        if timeout_seconds and (time.time() - start_time > timeout_seconds):
            print(
                f"[TRANSLATION_TIMEOUT] Job exceeded timeout threshold of {timeout_seconds}s.",
                file=sys.stderr,
            )
            raise TranslationTimeoutError(
                f"Translation job timed out after {timeout_seconds} seconds."
            )

        chunk_id = chunk.get("chunk_id", idx + 1)

        # Notify progress callback
        if progress_callback:
            progress_callback(
                idx + 1,
                total_chunks,
                f"Hissə {idx + 1}/{total_chunks} tərcümə olunur...",
            )

        # --- retry_failed_only: preserve already-successful chunks ---
        if retry_failed_only and chunk.get("status") == "success":
            translated_count += 1
            continue

        text: str = chunk.get("text", "")
        context_prefix: str = chunk.get("context_prefix", "")

        # --- skip empty chunks ---
        if not text.strip():
            chunk["translated_text"] = ""
            chunk["translated_footnotes"] = []
            chunk["status"] = "skipped"
            chunk["translation_error"] = None
            continue

        # --- translate body text ---
        try:
            chunk["translated_text"] = _translate_text(
                client, model_name, text, context_prefix
            )
            chunk["status"] = "success"
            chunk["translation_error"] = None
        except (TranslationRateLimitExceeded, ConnectionDroppedError, TranslationTimeoutError):
            raise
        except Exception as exc:
            print(
                f"[CHUNK_TRANSLATION_FAILED] Chunk #{chunk_id} body failed: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            chunk["translated_text"] = ""
            chunk["status"] = "failed"
            chunk["translation_error"] = str(exc)
            failed_count += 1
            chunk["translated_footnotes"] = []
            continue

        # --- translate footnotes ---
        raw_footnotes: List[Dict[str, Any]] = chunk.get("footnotes", [])
        translated_footnotes: List[Dict[str, Any]] = []

        if translate_footnotes:
            seen_ids: set = set()
            for fn in raw_footnotes:
                fn_id = fn.get("footnote_id")
                fn_text = fn.get("text", "")
                if fn_id in seen_ids or not fn_text.strip():
                    continue
                seen_ids.add(fn_id)

                try:
                    translated_fn_text = _translate_footnote(client, model_name, fn_text)
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn_text,
                        "translated_text": translated_fn_text,
                    })
                except (TranslationRateLimitExceeded, ConnectionDroppedError, TranslationTimeoutError):
                    raise
                except Exception as exc:
                    print(
                        f"[CHUNK_TRANSLATION_FAILED] Footnote [{fn_id}] in chunk #{chunk_id} failed: {exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn_text,
                        "translated_text": "",
                        "translation_error": str(exc),
                    })
        else:
            seen_ids = set()
            for fn in raw_footnotes:
                fn_id = fn.get("footnote_id")
                if fn_id not in seen_ids:
                    seen_ids.add(fn_id)
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn.get("text", ""),
                        "translated_text": None,
                    })

        chunk["translated_footnotes"] = translated_footnotes
        translated_count += 1

    result["translated_chunk_count"] = translated_count
    result["failed_chunk_count"] = failed_count

    return result
