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
from typing import Any, Callable, Dict, List, Optional, Tuple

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


# Academic Azerbaijani system prompt — detailed for legal/academic quality
_SYSTEM_PROMPT = """\
Sən ixtisaslı hüquqi və akademik tərcüməçisən. Sənin vəzifən Alman, İngilis, Yapon \
və digər dillərdəki akademik və hüquqi sənədləri rəsmi, təbii Azərbaycan dilinə (latın əlifbası) \
dəqiq şəkildə tərcümə etməkdir.

## ƏSas Qaydalar

1. **Dil keyfiyyəti**: Tərcümə rəsmi akademik Azərbaycan dilində olmalıdır. Söz-söz \
(hərfi) tərcümədən qaçın. Cümləni Azərbaycan dilinin qrammatik quruluşuna uyğunlaşdırın.

2. **Hüquqi terminologiya**: Alman hüquqi terminlərini düzgün çevirin:
   - Gestaltungsrecht(e) → formalaşdırma hüququ / hüquqi formalaşdırma (ixtiyari hüquq)
   - Schuldverhältnis → borc münasibəti
   - Willenserklärung → iradə bəyanı
   - Rechtsgeschäft → hüquqi əməliyyat
   - Anfechtung → etiraz / ləğvetmə
   - BGB (Bürgerliches Gesetzbuch) → Alman Mülki Məcəlləsi (AMM)
   - Sachenrecht → əşya hüququ
   - Obligationenrecht → öhdəliklər hüququ
   Yeni termin uydurmayın; standart Azərbaycan hüquq lüğətindən istifadə edin.

3. **Məntiqi ardıcıllıq**: Hüquqi məntiqi, şərtləri, istisnalar və fərqli anlayışları \
mütləq qoruyun. "Yalnız A halında B tətbiq edilir" — bu fərqi silmək olmaz.

4. **Saxlanılacaq elementlər** (dəyişmədən saxlayın):
   - Şəxs adları, yer adları
   - Tarixlər və rəqəmlər
   - § (paragraf işarəsi) və maddə nömrələri: §123, Art. 5
   - Biblioqrafik istinadlar, DOI, ISBN, URL, kod identifikatorları
   - Jurnal/kitab adları (kursivdə qalsın)
   - Açar sözlər (Keywords bölməsindəki siyahılar)

5. **Struktur**: Başlıqlar, sıra nömrələri, abzas quruluşu olduğu kimi saxlanılsın. \
Cədvəl sütun ayırıcısı ( | ) olduğu kimi saxlanılsın.

6. **Qadağalar**:
   - İzahedici qeyd əlavə etmə
   - Məzmun uydurma, olmayan fikir əlavə etmə
   - Mənbənin qüsurlu/natamam hissəsini "düzəltmə"
   - URL, DOI, kod içindəki mətni tərcümə etmə
   - Atıf açar sözlərini (et al., ibid., op. cit.) dəyişmə

7. **Natamam mətn**: Cümlə əgər kəsilərsə (hissə-hissə çevrilmə zamanı), yalnız \
mövcud mətni çevir, sonu tamamlama.

Yalnız tərcümə mətnini qaytarın. Heç bir izahat, başlıq və ya formatlaşdırma əlavə etmə.\
"""

_FOOTNOTE_SYSTEM_PROMPT = """\
Sən akademik hüquqi sənədlərin istinad qeydlərini Azərbaycan dilinə tərcümə edən \
ixtisaslı tərcüməçisən.

Qaydalar:
- Yalnız izahedici mətn hissəsini çevir.
- Müəllif adları, jurnal adları, il, cild, səhifə kimi biblioqrafik məlumatları \
  dəyişmə.
- DOI, URL, ISBN, ISSN dəyişmə.
- Yalnız tərcümə mətnini qaytarın.\
"""

# Suffix added when footnotes are batched with the body call
_FOOTNOTE_BATCH_SEPARATOR = "\n\n---QEYD---\n"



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
    """Classify exception into a structured error category string.

    Returns one of:
    - "DAILY_QUOTA": Daily/project-level quota exhausted — do NOT retry on any model.
    - "RATE_LIMIT":  Per-minute rate limit — short-term, retry with backoff.
    - "CONNECTION_DROPPED": Network socket dropped.
    - "TIMEOUT": Server timeout or deadline exceeded.
    - "OTHER": Non-retryable error (auth, bad request, etc.).
    """
    err_str = str(exc).lower()

    # Daily/project quota: daily limit, billing, plan — no retry will help
    if any(kw in err_str for kw in (
        "daily", "per day", "per_day", "billing", "project_quota", "project quota",
        "free tier", "upgrade", "insufficient_quota",
    )):
        return "DAILY_QUOTA"

    # Per-minute rate limit (429): retry with backoff + model fallback
    if any(kw in err_str for kw in (
        "429", "rate", "resource_exhausted", "resourceexhausted",
        "too many requests", "toomanyrequests",
    )):
        return "RATE_LIMIT"

    # Network/socket drops
    if any(kw in err_str for kw in (
        "10054", "connection reset", "forcibly closed",
        "remotedisconnected", "connection closed", "broken pipe",
        "econnreset", "connection refused",
    )):
        return "CONNECTION_DROPPED"

    # Transient server errors and timeouts
    if any(kw in err_str for kw in (
        "503", "500", "502", "timeout", "timed out",
        "deadline exceeded", "unavailable",
    )):
        return "TIMEOUT"

    return "OTHER"


def _extract_usage_metadata(response) -> Dict[str, Any]:
    """Safely extract token usage metadata from a Gemini API response."""
    usage: Dict[str, Any] = {
        "prompt_tokens": None,
        "candidates_tokens": None,
        "total_tokens": None,
    }
    try:
        meta = getattr(response, "usage_metadata", None)
        # Guard against MagicMock returning a MagicMock instead of None
        if meta is not None and not callable(meta):
            pt = getattr(meta, "prompt_token_count", None)
            ct = getattr(meta, "candidates_token_count", None)
            tt = getattr(meta, "total_token_count", None)
            # Only store integers, not MagicMock
            usage["prompt_tokens"] = pt if isinstance(pt, int) else None
            usage["candidates_tokens"] = ct if isinstance(ct, int) else None
            usage["total_tokens"] = tt if isinstance(tt, int) else None
    except Exception:
        pass
    return usage


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars/token for Latin/German/Azerbaijani text.

    This is a conservative estimate. Use only for pre-request size checks.
    Actual token count depends on the tokenizer and language mix.
    """
    return max(1, len(text) // 4)


def _call_api(
    client,
    model: str,
    system_prompt: str,
    user_text: str,
) -> Tuple[str, Dict[str, Any]]:
    """Make a Gemini API call with rate-limit throttling, retries, and model fallback.

    Returns:
        Tuple of (response_text, usage_metadata_dict)

    Raises:
        TranslationRateLimitExceeded: When RPM limits exhausted across all models.
        TranslationRateLimitExceeded: Also for daily quota exhaustion (no retry).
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

        # Max retries: 2 for rate limits (saves quota), 3 for transient errors
        for attempt in range(1, MAX_RETRIES + 1):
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
                text_out = (response.text or "").strip()
                usage = _extract_usage_metadata(response)
                usage["model_used"] = target_model
                usage["attempts"] = attempt
                return text_out, usage

            except Exception as exc:
                last_exc = exc
                error_type = _classify_error(exc)
                last_error_type = error_type

                if error_type == "DAILY_QUOTA":
                    # Daily quota is exhausted — no retry on ANY model will help
                    print(
                        f"[DAILY_QUOTA_EXHAUSTED] Project/daily quota exhausted on '{target_model}'. "
                        f"No retry will help until quota resets: {exc}",
                        file=sys.stderr,
                    )
                    raise TranslationRateLimitExceeded(
                        f"[RATE_LIMIT_EXCEEDED] Daily/project quota exhausted. "
                        f"No further retries will help until quota resets. Original error: {exc}"
                    ) from exc

                elif error_type == "RATE_LIMIT":
                    print(
                        f"[RATE_LIMIT_EXCEEDED] Model '{target_model}' (attempt {attempt}/{MAX_RETRIES}): {exc}",
                        file=sys.stderr,
                    )
                    # Only retry once for RPM limits — quickly fall back to next model
                    if attempt < 2:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    else:
                        if model_idx + 1 < len(models_to_try):
                            next_model = models_to_try[model_idx + 1]
                            print(
                                f"[MODEL_FALLBACK_TRIGGERED] Rate limit on '{target_model}'. "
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
                    if attempt < 2:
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

    if last_error_type in ("RATE_LIMIT", "DAILY_QUOTA"):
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


def _translate_text(
    client, model: str, text: str, context_prefix: str = ""
) -> Tuple[str, Dict[str, Any]]:
    """Translate a body text segment. Returns (translated_text, usage_metadata)."""
    if context_prefix:
        user_message = (
            f"[Əvvəlki parçanın sonu — yalnız kontekst üçün, tərcümə etmə]:\n"
            f"{context_prefix}\n\n"
            f"[Tərcümə ediləcək mətn]:\n{text}"
        )
    else:
        user_message = text

    return _call_api(client, model, _SYSTEM_PROMPT, user_message)


def _translate_footnote(
    client, model: str, footnote_text: str
) -> Tuple[str, Dict[str, Any]]:
    """Translate a single footnote text. Returns (translated_text, usage_metadata)."""
    return _call_api(client, model, _FOOTNOTE_SYSTEM_PROMPT, footnote_text)


def _translate_body_with_footnotes(
    client, model: str, body_text: str, footnotes: List[Dict[str, Any]],
    context_prefix: str = "",
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Translate body text and its footnotes in a single API call.

    Returns:
        (translated_body, translated_footnotes_list, usage_metadata)
    """
    if not footnotes:
        translated, usage = _translate_text(client, model, body_text, context_prefix)
        return translated, [], usage

    # Build combined request
    fn_block = ""
    for fn in footnotes:
        fn_block += f"{_FOOTNOTE_BATCH_SEPARATOR}[QEYD {fn['footnote_id']}]: {fn['text']}"

    combined_prompt = (
        f"Aşağıdakı mətn hissəsini VƏ ona aid olan qeydləri (---QEYD--- bölmələri) "
        f"Azərbaycan dilinə çevirin.\n\n"
        f"Hər bir ---QEYD--- bölməsini eyni formatda saxlayın.\n\n"
        f"[Əsas mətn]:\n{body_text}"
        f"{fn_block}"
    )

    if context_prefix:
        full_prompt = (
            f"[Əvvəlki parçanın sonu — yalnız kontekst üçün, tərcümə etmə]:\n"
            f"{context_prefix}\n\n{combined_prompt}"
        )
    else:
        full_prompt = combined_prompt

    raw_response, usage = _call_api(client, model, _SYSTEM_PROMPT, full_prompt)

    # Parse out the body translation and footnote translations
    parts = raw_response.split(_FOOTNOTE_BATCH_SEPARATOR.strip())
    translated_body = parts[0].strip()

    translated_footnotes: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for fn in footnotes:
        fn_id = fn["footnote_id"]
        if fn_id in seen_ids:
            continue
        seen_ids.add(fn_id)

        # Try to find matching translated footnote in response
        fn_translated = ""
        marker = f"[QEYD {fn_id}]:"
        for part in parts[1:]:
            if marker in part:
                fn_translated = part.replace(marker, "").strip()
                break

        translated_footnotes.append({
            "footnote_id": fn_id,
            "text": fn["text"],
            "translated_text": fn_translated if fn_translated else fn["text"],
        })

    return translated_body, translated_footnotes, usage


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def translate_chunks(
    chunked_doc: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    translate_footnotes: bool = True,
    batch_footnotes: bool = False,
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
        batch_footnotes: If True, footnotes are translated in the same
            API call as their body paragraph, reducing total API requests.
        retry_failed_only: If True, only re-translate chunks where status=="failed".
        progress_callback: Optional callback func(chunk_idx, total_chunks, status_text).
        timeout_seconds: Maximum total duration in seconds before aborting cleanly.

    Returns:
        Augmented copy of chunked_doc containing translation results plus
        an "api_usage" summary dict.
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

    # Token usage accumulation
    total_prompt_tokens = 0
    total_candidates_tokens = 0
    total_api_calls = 0
    models_used: set = set()

    # Per-document-run in-memory caches
    chunk_cache: Dict[Tuple[str, str, str, Tuple], Tuple[str, List[Dict[str, Any]]]] = {}
    footnote_cache: Dict[Tuple[str, str], str] = {}
    cache_hits = 0

    def _accumulate_usage(usage: Dict[str, Any]) -> None:
        nonlocal total_prompt_tokens, total_candidates_tokens, total_api_calls
        total_api_calls += 1
        if usage.get("model_used"):
            models_used.add(usage["model_used"])
        pt = usage.get("prompt_tokens")
        ct = usage.get("candidates_tokens")
        if pt is not None:
            total_prompt_tokens += pt
        if ct is not None:
            total_candidates_tokens += ct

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

        # --- translate body text (+ footnotes if batching enabled) ---
        raw_footnotes: List[Dict[str, Any]] = chunk.get("footnotes", [])
        unique_footnotes: List[Dict[str, Any]] = []
        if translate_footnotes and batch_footnotes:
            seen_ids: set = set()
            for fn in raw_footnotes:
                fn_id = fn.get("footnote_id")
                fn_text = fn.get("text", "")
                if fn_id not in seen_ids and fn_text.strip():
                    seen_ids.add(fn_id)
                    unique_footnotes.append(fn)

        # Check per-run chunk cache
        fn_signature = (
            tuple((str(fn.get("footnote_id")), fn.get("text", "").strip()) for fn in unique_footnotes)
            if (translate_footnotes and batch_footnotes and unique_footnotes)
            else ()
        )
        chunk_cache_key = (model_name, text.strip(), context_prefix.strip(), fn_signature)

        if chunk_cache_key in chunk_cache:
            cached_body, cached_footnotes = chunk_cache[chunk_cache_key]
            chunk["translated_text"] = cached_body
            chunk["translated_footnotes"] = copy.deepcopy(cached_footnotes)
            chunk["status"] = "success"
            chunk["translation_error"] = None
            chunk["usage"] = {
                "prompt_tokens": 0,
                "candidates_tokens": 0,
                "model_used": model_name,
                "cached": True,
            }
            translated_count += 1
            cache_hits += 1
            continue

        try:
            if translate_footnotes and batch_footnotes and unique_footnotes:
                # Batch: body + footnotes in one API call
                translated_body, translated_footnotes_list, usage = _translate_body_with_footnotes(
                    client, model_name, text, unique_footnotes, context_prefix
                )
                chunk["translated_text"] = translated_body
                chunk["translated_footnotes"] = translated_footnotes_list
            else:
                # Body only (footnotes handled separately below)
                translated_body, usage = _translate_text(client, model_name, text, context_prefix)
                chunk["translated_text"] = translated_body
                chunk["translated_footnotes"] = []

            _accumulate_usage(usage)
            chunk["status"] = "success"
            chunk["translation_error"] = None
            chunk["usage"] = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "candidates_tokens": usage.get("candidates_tokens"),
                "model_used": usage.get("model_used"),
            }

            # Cache successful non-empty translations
            if translated_body:
                chunk_cache[chunk_cache_key] = (
                    translated_body,
                    copy.deepcopy(chunk.get("translated_footnotes", [])),
                )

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

        # --- translate footnotes separately (only if not already batched) ---
        if translate_footnotes and not (batch_footnotes and unique_footnotes):
            translated_footnotes: List[Dict[str, Any]] = []
            seen_ids_sep: set = set()
            for fn in raw_footnotes:
                fn_id = fn.get("footnote_id")
                fn_text = fn.get("text", "")
                if fn_id in seen_ids_sep or not fn_text.strip():
                    continue
                seen_ids_sep.add(fn_id)

                fn_cache_key = (model_name, fn_text.strip())
                if fn_cache_key in footnote_cache:
                    fn_trans = footnote_cache[fn_cache_key]
                    cache_hits += 1
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn_text,
                        "translated_text": fn_trans,
                    })
                    continue

                try:
                    fn_trans, fn_usage = _translate_footnote(client, model_name, fn_text)
                    _accumulate_usage(fn_usage)
                    if fn_trans:
                        footnote_cache[fn_cache_key] = fn_trans
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn_text,
                        "translated_text": fn_trans,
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

            chunk["translated_footnotes"] = translated_footnotes

        elif not translate_footnotes:
            # Build untranslated footnote stubs
            translated_footnotes_stub: List[Dict[str, Any]] = []
            seen_ids_stub: set = set()
            for fn in raw_footnotes:
                fn_id = fn.get("footnote_id")
                if fn_id not in seen_ids_stub:
                    seen_ids_stub.add(fn_id)
                    translated_footnotes_stub.append({
                        "footnote_id": fn_id,
                        "text": fn.get("text", ""),
                        "translated_text": None,
                    })
            chunk["translated_footnotes"] = translated_footnotes_stub

        translated_count += 1

    elapsed_seconds = time.time() - start_time

    # Build API usage summary
    api_usage_summary = {
        "total_api_calls": total_api_calls,
        "total_prompt_tokens": total_prompt_tokens if total_prompt_tokens > 0 else None,
        "total_candidates_tokens": total_candidates_tokens if total_candidates_tokens > 0 else None,
        "total_tokens": (
            (total_prompt_tokens + total_candidates_tokens)
            if (total_prompt_tokens > 0 or total_candidates_tokens > 0)
            else None
        ),
        "models_used": sorted(models_used),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "translated_chunks": translated_count,
        "failed_chunks": failed_count,
        "total_chunks": total_chunks,
        "footnotes_batched": batch_footnotes and translate_footnotes,
        "cache_hits": cache_hits,
    }

    _print_translation_summary(api_usage_summary)

    result["translated_chunk_count"] = translated_count
    result["failed_chunk_count"] = failed_count
    result["api_usage"] = api_usage_summary

    return result


def _print_translation_summary(summary: Dict[str, Any]) -> None:
    """Print a formatted translation usage summary to stderr."""
    total_tok = summary.get("total_tokens")
    prompt_tok = summary.get("total_prompt_tokens")
    cand_tok = summary.get("total_candidates_tokens")

    tok_str = (
        f"{total_tok} tokens ({prompt_tok} prompt + {cand_tok} output)"
        if total_tok is not None else "unavailable"
    )

    print(
        f"\n[TRANSLATION_SUMMARY]\n"
        f"  Chunks: {summary['translated_chunks']}/{summary['total_chunks']} translated, "
        f"{summary['failed_chunks']} failed\n"
        f"  API calls: {summary['total_api_calls']}\n"
        f"  Tokens: {tok_str}\n"
        f"  Models used: {', '.join(summary['models_used']) or 'unknown'}\n"
        f"  Footnotes batched: {summary['footnotes_batched']}\n"
        f"  Elapsed: {summary['elapsed_seconds']}s\n",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Single-Request Translation Mode (experimental)
# ---------------------------------------------------------------------------

# Estimated safe input token limit for single-request mode
_SINGLE_REQUEST_MAX_INPUT_CHARS = 12000  # ~3000 tokens
_SINGLE_REQUEST_MIN_OUTPUT_TOKENS = 4096


def translate_document_single_request(
    chunked_doc: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Experimental: Translate an entire (short) document in one API call.

    Instead of per-chunk requests, sends all document text in a single call with
    structured output instructions mapping source paragraph IDs to translations.

    Advantages:
    - Fewer API calls for short documents.
    - Better cross-paragraph context for the model.

    Limitations:
    - Only suitable for documents under ~12,000 chars (~3,000 input tokens).
    - Output token limit is still 4,096 — long documents may be truncated.
    - Single point of failure: one error fails the entire document.
    - Does not guarantee formatting preservation.
    - Cannot claim to bypass API quota — one call still consumes tokens.

    Args:
        chunked_doc: Output from chunk_document().
        api_key: Gemini API key.
        model: Model name override.

    Returns:
        Dict with translated chunks and api_usage summary.
        On size rejection, returns success=False with an explanatory error.
    """
    start_time = time.time()

    if not isinstance(chunked_doc, dict) or not chunked_doc.get("success"):
        return {
            **chunked_doc,
            "success": False,
            "error": "Invalid or failed chunked_doc input.",
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
            "api_usage": {},
            "single_request_mode": True,
        }

    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key

    try:
        client = _get_client()
    except (ImportError, EnvironmentError) as exc:
        return {
            **chunked_doc,
            "success": False,
            "error": str(exc),
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
            "api_usage": {},
            "single_request_mode": True,
        }

    model_name = model or _get_model_name()
    chunks = chunked_doc.get("chunks", [])

    # Build combined text with paragraph ID markers
    all_text_parts: List[str] = []
    chunk_ids = []
    total_chars = 0

    for chunk in sorted(chunks, key=lambda c: c.get("chunk_id", 0)):
        cid = chunk.get("chunk_id")
        text = chunk.get("text", "").strip()
        if not text:
            continue
        all_text_parts.append(f"[PARA_{cid}]\n{text}")
        chunk_ids.append(cid)
        total_chars += len(text)

    # Estimate token count
    estimated_input_tokens = _estimate_tokens("\n\n".join(all_text_parts)) + 200  # +200 for prompt

    if total_chars > _SINGLE_REQUEST_MAX_INPUT_CHARS:
        return {
            **chunked_doc,
            "success": False,
            "error": (
                f"Document too large for single-request mode: {total_chars} chars "
                f"(~{estimated_input_tokens} tokens). "
                f"Maximum is {_SINGLE_REQUEST_MAX_INPUT_CHARS} chars. "
                f"Use chunked mode (translate_chunks) for larger documents."
            ),
            "translated_chunk_count": 0,
            "failed_chunk_count": 0,
            "api_usage": {"estimated_input_tokens": estimated_input_tokens},
            "single_request_mode": True,
        }

    combined_text = "\n\n".join(all_text_parts)
    prompt = (
        f"Aşağıdakı sənədi Azərbaycan dilinə çevirin.\n"
        f"Hər parçanın əvvəlindəki [PARA_N] etiketini dəyişmədən saxlayın.\n"
        f"Yalnız mətn hissələrini çevirin; etiketləri, nömrələri, DOI-ları dəyişməyin.\n\n"
        f"{combined_text}"
    )

    print(
        f"[SINGLE_REQUEST_MODE] Sending {total_chars} chars (~{estimated_input_tokens} est. tokens) "
        f"in one API call to model '{model_name}'...",
        file=sys.stderr,
    )

    try:
        raw_response, usage = _call_api(client, model_name, _SYSTEM_PROMPT, prompt)
        usage["model_used"] = usage.get("model_used", model_name)
    except Exception as exc:
        return {
            **chunked_doc,
            "success": False,
            "error": f"Single-request translation failed: {exc}",
            "translated_chunk_count": 0,
            "failed_chunk_count": len(chunks),
            "api_usage": {"total_api_calls": 1, "error": str(exc)},
            "single_request_mode": True,
        }

    # Parse response by [PARA_N] markers
    import re as _re
    para_pattern = _re.compile(r"\[PARA_(\d+)\]\s*")
    para_blocks = para_pattern.split(raw_response)

    translated_map: Dict[int, str] = {}
    i = 1
    while i + 1 < len(para_blocks):
        try:
            pid = int(para_blocks[i])
            translated_text = para_blocks[i + 1].strip()
            translated_map[pid] = translated_text
        except (ValueError, IndexError):
            pass
        i += 2

    # Detect possible truncation
    missing_ids = [cid for cid in chunk_ids if cid not in translated_map]
    truncation_warning = None
    if missing_ids:
        truncation_warning = (
            f"Possible output truncation: {len(missing_ids)} chunks missing from response: "
            f"{missing_ids}. Do not treat this as a complete translation."
        )
        print(f"[TRUNCATION_WARNING] {truncation_warning}", file=sys.stderr)

    # Build result
    result = copy.deepcopy(chunked_doc)
    result_chunks: List[Dict[str, Any]] = result.get("chunks", [])
    translated_count = 0
    failed_count = 0

    for chunk in result_chunks:
        cid = chunk.get("chunk_id")
        if cid in translated_map:
            chunk["translated_text"] = translated_map[cid]
            chunk["status"] = "success"
            chunk["translation_error"] = None
            chunk["translated_footnotes"] = []
            translated_count += 1
        else:
            chunk["translated_text"] = ""
            chunk["status"] = "failed"
            chunk["translation_error"] = "Not found in single-request response (possible truncation)"
            chunk["translated_footnotes"] = []
            failed_count += 1

    elapsed = round(time.time() - start_time, 2)
    api_usage_summary = {
        "total_api_calls": 1,
        "total_prompt_tokens": usage.get("prompt_tokens"),
        "total_candidates_tokens": usage.get("candidates_tokens"),
        "total_tokens": (
            (usage.get("prompt_tokens") or 0) + (usage.get("candidates_tokens") or 0)
        ) or None,
        "estimated_input_tokens": estimated_input_tokens,
        "models_used": [usage.get("model_used", model_name)],
        "elapsed_seconds": elapsed,
        "translated_chunks": translated_count,
        "failed_chunks": failed_count,
        "total_chunks": len(chunks),
        "truncation_warning": truncation_warning,
    }

    _print_translation_summary(api_usage_summary)

    result["translated_chunk_count"] = translated_count
    result["failed_chunk_count"] = failed_count
    result["api_usage"] = api_usage_summary
    result["single_request_mode"] = True
    result["truncation_warning"] = truncation_warning

    return result


