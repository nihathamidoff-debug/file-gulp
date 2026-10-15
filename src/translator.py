"""AI translation module for academic and legal document chunks.

Translates chunked academic and legal documents into natural, formal Azerbaijani
using the Google Gemini API (google-genai SDK). Designed to be called after
chunk_document() from src/chunker.py.

Key Features & Resilience:
- Production Fallback Cascade: Configurable model sequence starting with
  gemini-3.8-flash and cascading through 11 models on rate limits, quota exhaustion,
  or model unavailability.
- Per-Model Request Limits: Configurable internal limits (default: 7 requests per model
  per run) to balance load across models while handling Google's quota independently.
- Lightweight Terminology Memory: Document-level glossary tracking ensuring consistent
  legal terminology across chunks without heavy RAG overhead.
- Model Adaptability: Automatic detection and adaptation for Gemma models (embedding
  instructions into prompt contents when system_instruction is unsupported).
- Strict Output Discipline & Structural Fidelity: Preserves footnotes, tables, headings,
  and citation markers.
- Resilient Error Categorization: Distinguishes quota/rate limits, auth errors, network drops,
  and transient timeouts.
"""

import os
import sys
import time
import copy
import random
import re
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple, Set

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
    def __init__(self, message: str, partial_result: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.partial_result = partial_result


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

# Centralized ordered fallback model sequence
FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]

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


# ---------------------------------------------------------------------------
# Core Legal Terminology & Lightweight Terminology Memory
# ---------------------------------------------------------------------------

CORE_LEGAL_TERMS: Dict[str, str] = {
    "gestaltungsrecht": "formalaşdırma hüququ (ixtiyari hüquq)",
    "schuldverhältnis": "borc münasibəti",
    "willenserklärung": "iradə bəyanı",
    "rechtsgeschäft": "hüquqi əməliyyat",
    "anfechtung": "etiraz / ləğvetmə (mübahisələndirmə)",
    "bgb": "Alman Mülki Məcəlləsi (AMM)",
    "sachenrecht": "əşya hüququ",
    "obligationenrecht": "öhdəliklər hüququ",
    "gutgläubig": "vicdanlı (xoşməramlı)",
    "treu und glauben": "vicdanlılıq və etibar prinsipi",
    "schadensersatz": "zərərin əvəzinin ödənilməsi",
    "verjährung": "iddia müddəti",
    "nichtigkeit": "əhəmiyyətsizlik (batillik)",
    "unwirksamkeit": "etibarsızlıq",
    "anspruch": "tələb hüququ (iddia)",
    "haftung": "məsuliyyət",
    "deliktsrecht": "delikt hüququ",
    "culpa in contrahendo": "müqavilə bağlanarkən təqsir (culpa in contrahendo)",
    "pacta sunt servanda": "müqavilələrə əməl olunmalıdır prinsipi",
    "force majeure": "fors-major (qarşısıalınmaz qüvvə)",
    "bona fide": "vicdanlılıqla (xoş məramla)",
    "res judicata": "qəti məhkəmə qərarı (res judicata)",
}


class TerminologyMemory:
    """Maintains compact document-level terminology consistency across chunks."""

    def __init__(self, initial_glossary: Optional[Dict[str, str]] = None):
        self._glossary: Dict[str, str] = {}
        if initial_glossary:
            for k, v in initial_glossary.items():
                if k and v:
                    self._glossary[k.strip().lower()] = v.strip()
        self._core_terms = CORE_LEGAL_TERMS

    def get_relevant_terms(self, text: str, max_terms: int = 15) -> List[Tuple[str, str]]:
        """Identify terminology memory items that appear in the target chunk text."""
        if not text:
            return []
        text_lower = text.lower()
        matched: List[Tuple[str, str]] = []
        # Check active session glossary first
        for term, equiv in self._glossary.items():
            if term in text_lower:
                matched.append((term, equiv))
                if len(matched) >= max_terms:
                    return matched
        # Check core legal vocabulary
        for term, equiv in self._core_terms.items():
            if term in text_lower and not any(m[0] == term for m in matched):
                matched.append((term, equiv))
                if len(matched) >= max_terms:
                    break
        return matched

    def format_prompt_block(self, text: str, max_terms: int = 15) -> str:
        """Format a compact gloss for inclusion in the user translation prompt."""
        terms = self.get_relevant_terms(text, max_terms=max_terms)
        if not terms:
            return ""
        return "\n".join(f"- {orig} → {trans}" for orig, trans in terms)

    def record_term(self, term: str, translation: str) -> None:
        """Dynamically record an established term equivalent for subsequent chunks."""
        if term and translation and len(term.strip()) >= 3 and len(self._glossary) < 100:
            self._glossary[term.strip().lower()] = translation.strip()


# ---------------------------------------------------------------------------
# Model Fallback Manager
# ---------------------------------------------------------------------------


class ModelFallbackManager:
    """Manages model cascade order, per-model request quotas, retry attempts, circuit breaking, and usage."""

    def __init__(
        self,
        primary_model: str = DEFAULT_MODEL,
        fallback_models: Optional[List[str]] = None,
        max_requests_per_model: Optional[int] = None,
    ):
        configured = fallback_models if fallback_models is not None else list(FALLBACK_MODELS)
        # Ensure primary_model is first, followed by remaining models without duplicates
        if primary_model in configured:
            ordered = [primary_model] + [m for m in configured if m != primary_model]
        else:
            ordered = [primary_model] + list(configured)
        self.models: List[str] = ordered

        if max_requests_per_model is not None:
            self.max_requests_per_model = max_requests_per_model
        else:
            try:
                self.max_requests_per_model = int(os.environ.get("GEMINI_MAX_REQUESTS_PER_MODEL", "7"))
            except ValueError:
                self.max_requests_per_model = 7

        # Separate counters per model
        self.successful_requests: Dict[str, int] = {m: 0 for m in self.models}
        self.failed_attempts: Dict[str, int] = {m: 0 for m in self.models}
        self.retries: Dict[str, int] = {m: 0 for m in self.models}
        self.total_attempts: Dict[str, int] = {m: 0 for m in self.models}
        # Alias for backward compatibility
        self.requests_per_model = self.total_attempts

        # Circuit breaker: consecutive transient failures per model
        self.consecutive_transient_failures: Dict[str, int] = {m: 0 for m in self.models}

        # Token usage per model
        self.tokens_per_model: Dict[str, Dict[str, int]] = {
            m: {"prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0} for m in self.models
        }

        # Model status: "active", "quota_exhausted", "unavailable", "circuit_broken", "limit_reached"
        self.model_status: Dict[str, str] = {m: "active" for m in self.models}
        self.model_errors: Dict[str, str] = {}
        self.fallback_events: List[Dict[str, Any]] = []
        self.current_model_idx: int = 0

    @property
    def total_request_attempts(self) -> int:
        """Total actual API attempts across all models."""
        return sum(self.total_attempts.values())

    @property
    def total_successful_requests(self) -> int:
        """Total successful API requests across all models."""
        return sum(self.successful_requests.values())

    @property
    def total_failed_attempts(self) -> int:
        """Total failed API attempts across all models."""
        return sum(self.failed_attempts.values())

    @property
    def total_retries(self) -> int:
        """Total retry attempts across all models."""
        return sum(self.retries.values())

    def get_eligible_models(self) -> List[str]:
        """Return currently eligible models in priority order."""
        eligible = []
        for m in self.models:
            # Check internal per-model limit (0 or negative means unlimited)
            if self.max_requests_per_model > 0 and self.total_attempts.get(m, 0) >= self.max_requests_per_model:
                if self.model_status.get(m) == "active":
                    self.mark_limit_reached(m)
                continue
            if self.model_status.get(m) != "active":
                continue
            eligible.append(m)
        return eligible

    def record_attempt(self, model: str, is_retry: bool = False) -> None:
        """Record an actual API attempt reaching Google GenAI."""
        self.total_attempts[model] = self.total_attempts.get(model, 0) + 1
        if is_retry:
            self.retries[model] = self.retries.get(model, 0) + 1

    def record_request_attempt(self, model: str, is_retry: bool = False) -> None:
        """Backward-compatible alias for record_attempt."""
        self.record_attempt(model, is_retry=is_retry)

    def record_success(self, model: str, usage: Dict[str, Any]) -> None:
        """Record a successful API call, update token counts, and reset circuit breaker."""
        self.successful_requests[model] = self.successful_requests.get(model, 0) + 1
        # Reset consecutive transient failure count on success
        self.consecutive_transient_failures[model] = 0

        if model in self.models:
            idx = self.models.index(model)
            self.current_model_idx = idx
            if self.max_requests_per_model > 0 and self.total_attempts[model] >= self.max_requests_per_model:
                self.mark_limit_reached(model)

        pt = usage.get("prompt_tokens") or 0
        ct = usage.get("candidates_tokens") or 0
        if model in self.tokens_per_model:
            self.tokens_per_model[model]["prompt_tokens"] += pt
            self.tokens_per_model[model]["candidates_tokens"] += ct
            self.tokens_per_model[model]["total_tokens"] += (pt + ct)

    def record_failure(self, model: str, error_type: str, error_msg: str) -> None:
        """Record a failed API attempt and update circuit breaker state."""
        self.failed_attempts[model] = self.failed_attempts.get(model, 0) + 1

        if error_type in ("TIMEOUT", "CONNECTION_DROPPED", "SERVICE_UNAVAILABLE"):
            self.consecutive_transient_failures[model] = self.consecutive_transient_failures.get(model, 0) + 1
            if self.consecutive_transient_failures[model] >= 2:
                self.trip_circuit_breaker(
                    model,
                    f"2 consecutive transient failures ({error_type}: {error_msg})"
                )

    def trip_circuit_breaker(self, model: str, reason: str) -> None:
        """Trip circuit breaker for model, skipping it for the remainder of this run."""
        if self.model_status.get(model) not in ("quota_exhausted", "unavailable", "circuit_broken"):
            self.model_status[model] = "circuit_broken"
            self.model_errors[model] = reason
            next_model = self._find_next_active(model)
            self.fallback_events.append({
                "from_model": model,
                "to_model": next_model,
                "reason": f"circuit_breaker: {reason}",
                "timestamp": time.time(),
            })
            print(
                f"[CIRCUIT_BREAKER_TRIPPED] Model '{model}' circuit breaker tripped: {reason}. "
                f"Skipping '{model}' for remaining chunks. Moving to '{next_model}'...",
                file=sys.stderr,
            )

    def mark_quota_exhausted(self, model: str, reason: str) -> None:
        if self.model_status.get(model) != "quota_exhausted":
            self.model_status[model] = "quota_exhausted"
            self.model_errors[model] = reason
            next_model = self._find_next_active(model)
            self.fallback_events.append({
                "from_model": model,
                "to_model": next_model,
                "reason": f"quota_exhausted: {reason}",
                "timestamp": time.time(),
            })
            print(
                f"[MODEL_QUOTA_EXHAUSTED] Model '{model}' quota/rate limit exhausted: {reason}. "
                f"Falling back to '{next_model}'...",
                file=sys.stderr,
            )

    def mark_unavailable(self, model: str, reason: str) -> None:
        if self.model_status.get(model) != "unavailable":
            self.model_status[model] = "unavailable"
            self.model_errors[model] = reason
            next_model = self._find_next_active(model)
            self.fallback_events.append({
                "from_model": model,
                "to_model": next_model,
                "reason": f"unavailable: {reason}",
                "timestamp": time.time(),
            })
            print(
                f"[MODEL_UNAVAILABLE] Model '{model}' unavailable: {reason}. "
                f"Falling back to '{next_model}'...",
                file=sys.stderr,
            )

    def mark_limit_reached(self, model: str) -> None:
        if self.model_status.get(model) == "active":
            self.model_status[model] = "limit_reached"
            next_model = self._find_next_active(model)
            self.fallback_events.append({
                "from_model": model,
                "to_model": next_model,
                "reason": f"request_limit_reached ({self.max_requests_per_model} attempts)",
                "timestamp": time.time(),
            })
            print(
                f"[MODEL_LIMIT_REACHED] Model '{model}' reached {self.max_requests_per_model} requests limit for this run. "
                f"Transitioning to '{next_model}'...",
                file=sys.stderr,
            )

    def get_skipped_models_with_reasons(self) -> Dict[str, str]:
        """Return dict of models that are not active and why."""
        skipped = {}
        for m, status in self.model_status.items():
            if status != "active":
                reason = self.model_errors.get(m, status)
                skipped[m] = f"{status}: {reason}" if reason != status else status
        return skipped

    def _find_next_active(self, current_model: str) -> Optional[str]:
        found = False
        for m in self.models:
            if m == current_model:
                found = True
                continue
            if found:
                if self.model_status.get(m) == "active":
                    if self.max_requests_per_model <= 0 or self.total_attempts.get(m, 0) < self.max_requests_per_model:
                        return m
        return None


# ---------------------------------------------------------------------------
# Translation Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
Sən akademik və hüquqi sənədlər üzrə baş peşəkar tərcüməçi və Azərbaycan dili redaktorusan. \
İxtisasın: müqayisəli hüquq, mülki hüquq, hüquq doktrinası, qanunvericilik, müqavilələr və elmi nəşrlərdir. \
Hədəf dil: Təbii, qrammatik cəhətdən qüsursuz, rəsmi-akademik Azərbaycan dilidir (latın əlifbası). \
Sənin vəzifən sözbəsöz (hərfi) tərcümə etmək deyil; müəllifin fikrini nəşr keyfiyyətli, səlis Azərbaycan dilində dəqiq ifadə etməkdir.

## Əsas Tərcümə Prinsipləri

1. **Məna ifadədən əvvəl gəlir**: Cümlənin mənasını və funksiyasını tam dərk etdikdən sonra tərcümə et. Mənbə dilin (Alman, İngilis və s.) sintaksisini kor-koranə kopyalama, fikri Azərbaycan dilinin təbii cümlə quruluşunda yenidən qur.
2. **Hüquqi terminologiya**: Hüquqi anlayışları kontekstdə müəyyən et. Birbaşa birsözlü qarşılığı olmayan anlayışları düzgün təhlil et. Bənzər, lakin hüquqi baxımdan fərqli anlayışları qarışdırma. Heç vaxt termini yalnız mənbə sözə oxşadığına görə seçmə.
3. **Terminologiya iyerarxiyası**:
   - Etibarlı istifadəyə əsaslanan oturuşmuş Azərbaycan hüquq terminologiyasına;
   - Azərbaycan Respublikasının müvafiq qanunvericiliyində və rəsmi hüquqi mənbələrdə ardıcıl işlədilən terminlərə;
   - Qəbul olunmuş akademik leksikaya üstünlük ver.
   - Birbaşa etibarlı qarşılıq olmadıqda, anlayışın mahiyyətini qoruyan yığcam təsviri ifadədən istifadə et.
   - Əsassız yeni termin uydurma.
4. **Kontekstə həssaslıq**: Mülki hüquq sisteminin spesifik terminlərini düzgün ver:
   - Gestaltungsrecht(e) → formalaşdırma hüququ / hüquqi formalaşdırma (ixtiyari hüquq)
   - Schuldverhältnis → borc münasibəti
   - Willenserklärung → iradə bəyanı
   - Rechtsgeschäft → hüquqi əməliyyat
   - Anfechtung → etiraz / ləğvetmə (mübahisələndirmə)
   - BGB (Bürgerliches Gesetzbuch) → Alman Mülki Məcəlləsi (AMM)
   - Sachenrecht → əşya hüququ
   - Obligationenrecht → öhdəliklər hüququ
5. **Mətn boyu ardıcıllıq**: Təkrar olunan anlayışlar üçün eyni tərcümə qarşılığını tətbiq et. Təqdim olunan lüğətə, termin yaddaşına və əvvəlki kontekstə mütləq riayət et. Yalnız üslubu rəngarəng göstərmək xatirinə sinonimlər arasında növbələşmə.
6. **Təbii və səlis Azərbaycan dili**: Azərbaycan dilinin söz sırasına, təbii söz uzlaşmasına, düzgün hal şəkilçilərinə və qoşmalarına riayət et. Hərfi kalkalardan, qondarma bürokratik ştamplardan və lüzumsuz mürəkkəbləşdirmədən qaçın.
7. **Hüquqi dəqiqliyin qorunması**: İnkar, öhdəlik, icazə, qadağa, şərt, istisna, səbəbiyyət, ziddiyyət, istinad və hüquqi qətilik dərəcələrini olduğu kimi qoru. Hüquqi iddiaları nə gücləndir, nə də zəiflət.
8. **Müəllifin arqumentasiyasının qorunması**: Müəllifin məntiqi ardıcıllığını, abzas inkişafını, fərqləndirmələrini, misallarını, istinadlarını və şərtlərini tam qoru. Əhəmiyyətli əsaslandırmaları xülasələşdirib ixtisar etmə.
9. **Məzmun uydurma qadağası**: Mətndə olmayan izahat, misal, iddia, istinad və ya fikir əlavə etmə. Qüsurlu/natamam hissələri özündən təxmin edərək "düzəltmə". Cümlə kəsilibsə, yalnız mövcud hissəni çevir.
10. **Akademik üslub**: Təcrübəli hüquqşünas alim kimi yaz: dəqiq, oxunaqlı, təmkinli və peşəkar.
11. **Mənbə dilinin xüsusiyyətləri**: Mürəkkəb alman və ingilis hüquq terminlərinin semantik tərkib hissələrini və funksiyasını müəyyən edərək tərcümə et.
12. **Strukturun və elementlərin toxunulmazlığı**:
   - Başlıqlar, abzaslar, nömrələmələr, siyahılar olduğu kimi saxlanılsın.
   - Cədvəl sütun ayırıcısı ( | ) saxlanılsın.
   - Şəxs adları, yer adları, tarixlər, rəqəmlər dəyişdirilməsin.
   - § (paragraf işarəsi), maddə nömrələri (§123, Art. 5) saxlanılsın.
   - Biblioqrafik istinadlar, DOI, ISBN, URL, kodlar, atıf abreviaturaları (et al., ibid., op. cit.) dəyişdirilməsin.
13. **Çıxış intizamı**:
   - YALNIZ tərcümə mətnini qaytarın.
   - Giriş, şərh, tərcüməçi qeydi, Markdown blokları (```) və ya keyfiyyət hesabatı ƏLAVƏ ETMƏYİN.

## Terminologiya Qərar Qəbulu Proseduru
Hər bir əsas termin üçün:
1. Mənbə cümlədə və kontekstdə mənasını müəyyən et.
2. Aid olduğu hüquq doktrinasını müəyyən et.
3. Təqdim olunan lüğəti və əvvəlki ekvivalentləri yoxla.
4. Etibarlı Azərbaycan dilindəki qarşılığı seç və ardıcıl tətbiq et.
5. Birbaşa qarşılıq olmadıqda anlayışı qoruyan yığcam təsviri ifadə işlət.
6. Çıxış mətni daxilində alternativ variantlar, mötərizədə lüğət qeydləri və ya şərh YAZMA.

## Yekun Daxili Keyfiyyət Yoxlanışı
Tərcüməni tamamlamazdan əvvəl daxili olaraq yoxla:
- Məna tam və sədaqətlə çatdırılıbmı?
- Cümlə azərbaycanlı hüquqşünas üçün təbii və səlis səslənirmi?
- Terminlər kontekstə uyğundurmu və ardıcıl işlənibmi?
- İnkar, şərt, istisna və istinadlar tam qorunubmu?
- Heç bir cümlə buraxılmayıb, təhrif edilməyib və ya uydurulmayıbmı?
- Tələb olunan struktur markerlər (o cümlədən [QEYD ...] bölmələri) yerindədirmi?
Yoxlama suallarını və ya şərhləri çıxışda ƏKS ETDİRMƏ.\
"""

_FOOTNOTE_SYSTEM_PROMPT = """\
Sən akademik və hüquqi sənədlərin istinad qeydlərini (footnote/endnote) peşəkar \
Azərbaycan dilinə tərcümə edən ixtisaslı tərcüməçi və hüquq redaktorusan.

## Əsas Qaydalar:
1. **Yalnız izahedici mətni çevir**: Qeyddəki substantiv izahatları səlis, rəsmi akademik Azərbaycan dilinə çevir.
2. **Biblioqrafik məlumatları toxunulmaz saxla**: Müəllif adları, kitab/məqalə adları, jurnal adları (kursiv daxil olmaqla), nəşr ili, cild, nömrə, səhifə göstəriciləri (s., p., pp., S., f., ff.) dəyişdirilmədən saxlanılsın.
3. **İdentifikatorlar**: DOI, URL, ISBN, ISSN, arxiv nömrələri dəyişdirilməsin.
4. **Standart atıf formulları**: ibid., et al., op. cit., supra, infra, v., vs. toxunulmaz saxlanılsın.
5. **Çıxış intizamı**: Yalnız tərcümə edilmiş qeyd mətnini qaytarın. Heç bir əlavə şərh və ya formatlaşdırma əlavə etməyin.\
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

    api_key = os.environ.get("GEMINI_API_KEY", "").strip().strip("'\"")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file:\n"
            "  GEMINI_API_KEY=your_key_here"
        )

    return genai.Client(api_key=api_key)


def _get_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def is_gemma_model(model: str) -> bool:
    """Check if model belongs to Gemma family (which does not support system_instruction)."""
    return "gemma" in (model or "").lower()


DEFAULT_MAX_RETRY_AFTER = float(os.environ.get("GEMINI_MAX_RETRY_AFTER", "5.0"))


def _extract_retry_after(exc: Exception) -> Optional[float]:
    """Safely extract Retry-After duration in seconds from an exception or its headers."""
    headers = None
    if hasattr(exc, "response") and hasattr(exc.response, "headers"):
        headers = exc.response.headers
    elif hasattr(exc, "headers"):
        headers = exc.headers

    if headers:
        val = None
        if hasattr(headers, "get"):
            val = headers.get("retry-after") or headers.get("Retry-After")
        if val is not None:
            try:
                return float(val)
            except (ValueError, TypeError):
                pass

    if hasattr(exc, "retry_after"):
        try:
            return float(exc.retry_after)
        except (ValueError, TypeError):
            pass

    err_str = str(exc).lower()
    match = re.search(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)", err_str)
    if match:
        try:
            return float(match.group(1))
        except (ValueError, TypeError):
            pass

    return None


def _calculate_retry_delay(
    attempt: int,
    exc: Optional[Exception] = None,
    max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
) -> float:
    """Calculate backoff delay for retry with jitter and Retry-After support.

    Attempt 1 retry (after 1st failure): ~1-2s (1.0 + uniform(0.0, 1.0))
    Attempt 2 retry (after 2nd failure): ~3-4s (3.0 + uniform(0.0, 1.0))
    Server-supplied Retry-After is respected up to max_retry_after.
    """
    if exc is not None:
        ra = _extract_retry_after(exc)
        if ra is not None and ra > 0:
            return min(ra, max_retry_after)

    if attempt == 1:
        base = 1.0
    else:
        base = 3.0

    return base + random.uniform(0.0, 1.0)


def _classify_error(exc: Exception) -> str:
    """Classify exception into a structured error category string.

    Returns one of:
    - "SYSTEM_INSTRUCTION_UNSUPPORTED": Model does not accept system_instruction.
    - "AUTH_ERROR": Authentication/permission error (do not fallback).
    - "MODEL_UNAVAILABLE": Model not found or not supported (HTTP 404).
    - "RATE_LIMIT": Per-minute or daily quota exhaustion (HTTP 429).
    - "CONNECTION_DROPPED": Network socket dropped.
    - "SERVICE_UNAVAILABLE": Service overloaded/unavailable (HTTP 503).
    - "TIMEOUT": Server timeout or deadline exceeded.
    - "OTHER": Non-retryable error (bad request, invalid parameter, etc.).
    """
    err_str = str(exc).lower()
    status_code = getattr(exc, "code", None)

    # 1. System instruction unsupported
    if ("system instruction" in err_str or "system_instruction" in err_str) and (
        "not supported" in err_str or "unsupported" in err_str
    ):
        return "SYSTEM_INSTRUCTION_UNSUPPORTED"

    # 2. Authentication / Permission errors
    if status_code in (401, 403) or any(kw in err_str for kw in (
        "unauthenticated", "invalid api key", "api_key_invalid", "api key not valid",
        "permission_denied", "permissiondenied", "forbidden"
    )):
        return "AUTH_ERROR"

    # 3. Model unavailable / Not found (HTTP 404 or unsupported on current tier/version)
    if status_code == 404 or any(kw in err_str for kw in (
        "not found", "is not found", "unsupported model", "model not found",
        "not supported for this api"
    )):
        return "MODEL_UNAVAILABLE"

    # 4. Rate limit / Quota exhaustion (HTTP 429 or resource exhausted)
    if status_code == 429 or any(kw in err_str for kw in (
        "429", "resource_exhausted", "resourceexhausted", "quota",
        "rate limit", "rate_limit", "too many requests", "toomanyrequests",
        "daily", "per day", "per_day", "billing", "free tier", "insufficient_quota"
    )):
        return "RATE_LIMIT"

    # 5. Network/socket drops
    if isinstance(exc, (ConnectionResetError, ConnectionRefusedError, BrokenPipeError)) or any(kw in err_str for kw in (
        "10054", "connection reset", "forcibly closed",
        "remotedisconnected", "connection closed", "broken pipe",
        "econnreset", "connection refused",
    )):
        return "CONNECTION_DROPPED"

    # 6. Service unavailable / Overloaded (HTTP 503, 502, 504)
    if status_code in (502, 503, 504) or any(kw in err_str for kw in (
        "503", "service unavailable", "overloaded", "server is temporarily overloaded", "temporarily unavailable",
    )):
        return "SERVICE_UNAVAILABLE"

    # 7. Transient server errors and timeouts
    if status_code in (500,) or isinstance(exc, TimeoutError) or any(kw in err_str for kw in (
        "500", "timeout", "timed out", "deadline exceeded", "unavailable",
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
        if meta is not None:
            pt = getattr(meta, "prompt_token_count", None)
            ct = getattr(meta, "candidates_token_count", None)
            tt = getattr(meta, "total_token_count", None)
            usage["prompt_tokens"] = pt if isinstance(pt, int) else None
            usage["candidates_tokens"] = ct if isinstance(ct, int) else None
            usage["total_tokens"] = tt if isinstance(tt, int) else None
    except Exception:
        pass
    return usage


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars/token for Latin/German/Azerbaijani text."""
    return max(1, len(text) // 4)


def _call_api(
    client,
    model: str,
    system_prompt: str,
    user_text: str,
    fallback_manager: Optional[ModelFallbackManager] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Make a Gemini API call with rate-limit throttling, retries, and model fallback.

    Returns:
        Tuple of (response_text, usage_metadata_dict)

    Raises:
        TranslationRateLimitExceeded: When rate/quota limits exhausted across models.
        ConnectionDroppedError: When network drops across all models.
        TranslationTimeoutError: When requests time out across all models.
        Exception: On non-retryable errors (e.g. invalid arguments, auth errors).
    """
    import google.genai.types as genai_types

    manager = fallback_manager
    if manager is None:
        # Standalone call (e.g. unit tests or single request mode): unlimited requests
        manager = ModelFallbackManager(primary_model=model, max_requests_per_model=0)

    models_to_try = manager.get_eligible_models()
    if not models_to_try:
        raise TranslationRateLimitExceeded(
            f"[RATE_LIMIT_EXCEEDED] All eligible models in fallback chain ({manager.models}) are exhausted or reached request limits."
        )

    last_exc: Optional[Exception] = None
    last_error_type: str = "OTHER"

    for target_model in models_to_try:
        if manager.model_status.get(target_model) != "active":
            continue
        if manager.max_requests_per_model > 0 and manager.total_attempts.get(target_model, 0) >= manager.max_requests_per_model:
            manager.mark_limit_reached(target_model)
            continue

        is_gemma = is_gemma_model(target_model)

        for attempt in range(1, MAX_RETRIES + 1):
            if manager.max_requests_per_model > 0 and manager.total_attempts.get(target_model, 0) >= manager.max_requests_per_model:
                manager.mark_limit_reached(target_model)
                break

            _enforce_rate_limit(target_model)
            manager.record_attempt(target_model, is_retry=(attempt > 1))

            try:
                if is_gemma:
                    # Gemma models do not accept system_instruction in GenerateContentConfig
                    contents = f"{system_prompt}\n\n---\n\n{user_text}"
                    config = genai_types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=4096,
                    )
                else:
                    contents = user_text
                    config = genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        max_output_tokens=4096,
                    )

                response = client.models.generate_content(
                    model=target_model,
                    contents=contents,
                    config=config,
                )
                text_out = (response.text or "").strip()
                usage = _extract_usage_metadata(response)
                usage["model_used"] = target_model
                usage["attempts"] = attempt
                manager.record_success(target_model, usage)
                return text_out, usage

            except Exception as exc:
                last_exc = exc
                error_type = _classify_error(exc)
                last_error_type = error_type
                manager.record_failure(target_model, error_type, str(exc))

                if error_type == "SYSTEM_INSTRUCTION_UNSUPPORTED" and not is_gemma:
                    print(
                        f"[SYSTEM_INSTRUCTION_ADAPT] Model '{target_model}' does not support system_instruction. "
                        f"Retrying with instructions in prompt contents...",
                        file=sys.stderr,
                    )
                    is_gemma = True
                    continue

                elif error_type == "AUTH_ERROR":
                    print(
                        f"[AUTH_ERROR] Authentication or permission failed on '{target_model}': {exc}",
                        file=sys.stderr,
                    )
                    raise

                elif error_type == "MODEL_UNAVAILABLE":
                    manager.mark_unavailable(target_model, str(exc))
                    break  # Move to next model immediately

                elif error_type == "RATE_LIMIT":
                    manager.mark_quota_exhausted(target_model, str(exc))
                    break  # Move to next model immediately

                elif error_type in ("CONNECTION_DROPPED", "TIMEOUT", "SERVICE_UNAVAILABLE"):
                    print(
                        f"[{error_type}] Model '{target_model}' transient error (attempt {attempt}/{MAX_RETRIES}): {exc}",
                        file=sys.stderr,
                    )
                    if manager.model_status.get(target_model) == "circuit_broken":
                        break

                    if attempt < MAX_RETRIES:
                        if manager.max_requests_per_model > 0 and manager.total_attempts.get(target_model, 0) >= manager.max_requests_per_model:
                            manager.mark_limit_reached(target_model)
                            break
                        delay = _calculate_retry_delay(attempt, exc=exc)
                        time.sleep(delay)
                        continue
                    else:
                        print(
                            f"[MODEL_FALLBACK_TRIGGERED] Transient error retries exhausted on '{target_model}'. "
                            f"Moving to next model...",
                            file=sys.stderr,
                        )
                        break

                else:
                    print(
                        f"[NON_RETRYABLE_ERROR] Non-retryable error on '{target_model}': {exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
                    raise

    # All candidate models exhausted
    print(
        f"[ALL_MODELS_EXHAUSTED] All candidate models ({models_to_try}) failed. Last error: {last_exc}",
        file=sys.stderr,
    )

    if last_error_type == "RATE_LIMIT":
        raise TranslationRateLimitExceeded(
            f"[RATE_LIMIT_EXCEEDED] All models ({manager.models}) exceeded rate/quota limits: {last_exc}"
        ) from last_exc
    elif last_error_type == "CONNECTION_DROPPED":
        raise ConnectionDroppedError(
            f"[CONNECTION_DROPPED] Network connection dropped across all models ({manager.models}): {last_exc}"
        ) from last_exc
    elif last_error_type in ("TIMEOUT", "SERVICE_UNAVAILABLE"):
        raise TranslationTimeoutError(
            f"[CONNECTION_TIMEOUT] Requests timed out or service unavailable across all models ({manager.models}): {last_exc}"
        ) from last_exc

    if last_exc is not None:
        raise last_exc
    raise TranslationRateLimitExceeded(
        f"[ALL_MODELS_EXHAUSTED] All eligible models in fallback chain ({manager.models}) are exhausted or reached request limits."
    )


def _translate_text(
    client,
    model: str,
    text: str,
    context_prefix: str = "",
    glossary_block: str = "",
    fallback_manager: Optional[ModelFallbackManager] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Translate a body text segment with optional context prefix and glossary memory."""
    parts = []
    if glossary_block:
        parts.append(f"[Təsdiqlənmiş terminlər lüğəti — bu terminləri göstərilən şəkildə işlədin]:\n{glossary_block}")
    if context_prefix:
        parts.append(
            f"[Əvvəlki parçanın sonu — yalnız kontekst üçün, tərcümə etmə]:\n"
            f"{context_prefix}"
        )
    parts.append(f"[Tərcümə ediləcək mətn]:\n{text}")
    user_message = "\n\n".join(parts)

    return _call_api(client, model, _SYSTEM_PROMPT, user_message, fallback_manager=fallback_manager)


def _translate_footnote(
    client,
    model: str,
    footnote_text: str,
    fallback_manager: Optional[ModelFallbackManager] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Translate a single footnote text."""
    return _call_api(client, model, _FOOTNOTE_SYSTEM_PROMPT, footnote_text, fallback_manager=fallback_manager)


def _translate_body_with_footnotes(
    client,
    model: str,
    body_text: str,
    footnotes: List[Dict[str, Any]],
    context_prefix: str = "",
    glossary_block: str = "",
    fallback_manager: Optional[ModelFallbackManager] = None,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Translate body text and its footnotes in a single API call."""
    if not footnotes:
        translated, usage = _translate_text(
            client,
            model,
            body_text,
            context_prefix=context_prefix,
            glossary_block=glossary_block,
            fallback_manager=fallback_manager,
        )
        return translated, [], usage

    # Build combined request
    fn_block = ""
    for fn in footnotes:
        fn_block += f"{_FOOTNOTE_BATCH_SEPARATOR}[QEYD {fn['footnote_id']}]: {fn['text']}"

    parts = []
    if glossary_block:
        parts.append(f"[Təsdiqlənmiş terminlər lüğəti — bu terminləri göstərilən şəkildə işlədin]:\n{glossary_block}")
    if context_prefix:
        parts.append(
            f"[Əvvəlki parçanın sonu — yalnız kontekst üçün, tərcümə etmə]:\n"
            f"{context_prefix}"
        )

    parts.append(
        f"Aşağıdakı mətn hissəsini VƏ ona aid olan qeydləri (---QEYD--- bölmələri) "
        f"Azərbaycan dilinə çevirin.\n\n"
        f"Hər bir ---QEYD--- bölməsini eyni formatda saxlayın.\n\n"
        f"[Əsas mətn]:\n{body_text}"
        f"{fn_block}"
    )
    full_prompt = "\n\n".join(parts)

    raw_response, usage = _call_api(
        client, model, _SYSTEM_PROMPT, full_prompt, fallback_manager=fallback_manager
    )

    # Parse out the body translation and footnote translations
    parts_resp = raw_response.split(_FOOTNOTE_BATCH_SEPARATOR.strip())
    translated_body = parts_resp[0].strip()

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
        for part in parts_resp[1:]:
            if marker in part:
                fn_translated = part.replace(marker, "").strip()
                break

        translated_footnotes.append({
            "footnote_id": fn_id,
            "text": fn["text"],
            "translated_text": fn_translated if fn_translated else fn["text"],
        })

    return translated_body, translated_footnotes, usage


def _build_api_usage_summary(
    fallback_manager: ModelFallbackManager,
    total_prompt_tokens: int,
    total_candidates_tokens: int,
    models_used: Set[str],
    final_models_by_chunk: Dict[int, str],
    failed_chunk_ids: List[int],
    translated_count: int,
    failed_count: int,
    total_chunks: int,
    batch_footnotes: bool,
    translate_footnotes: bool,
    cache_hits: int,
    start_time: float,
) -> Dict[str, Any]:
    """Build a comprehensive API usage and fallback tracking summary."""
    elapsed_seconds = round(time.time() - start_time, 2)
    total_tokens = (
        (total_prompt_tokens + total_candidates_tokens)
        if (total_prompt_tokens > 0 or total_candidates_tokens > 0)
        else None
    )

    per_model_stats = {}
    for m in fallback_manager.models:
        per_model_stats[m] = {
            "successful_requests": fallback_manager.successful_requests.get(m, 0),
            "failed_attempts": fallback_manager.failed_attempts.get(m, 0),
            "retries": fallback_manager.retries.get(m, 0),
            "total_attempts": fallback_manager.total_attempts.get(m, 0),
            "status": fallback_manager.model_status.get(m, "active"),
            "tokens": fallback_manager.tokens_per_model.get(m, {
                "prompt_tokens": 0, "candidates_tokens": 0, "total_tokens": 0
            }),
        }

    model_usage_summary = {}
    for m in final_models_by_chunk.values():
        if m and m != "none":
            model_usage_summary[m] = model_usage_summary.get(m, 0) + 1

    return {
        "total_api_calls": fallback_manager.total_request_attempts,
        "total_successful_requests": fallback_manager.total_successful_requests,
        "total_failed_attempts": fallback_manager.total_failed_attempts,
        "total_retries": fallback_manager.total_retries,
        "total_prompt_tokens": total_prompt_tokens if total_prompt_tokens > 0 else None,
        "total_candidates_tokens": total_candidates_tokens if total_candidates_tokens > 0 else None,
        "total_tokens": total_tokens,
        "models_used": sorted(models_used),
        "models_skipped": fallback_manager.get_skipped_models_with_reasons(),
        "failed_chunk_ids": list(failed_chunk_ids),
        "requests_per_model": {m: c for m, c in fallback_manager.requests_per_model.items() if c > 0},
        "tokens_per_model": {m: tok for m, tok in fallback_manager.tokens_per_model.items() if tok["total_tokens"] > 0},
        "per_model_stats": per_model_stats,
        "total_request_attempts": fallback_manager.total_request_attempts,
        "fallback_occurred": len(fallback_manager.fallback_events) > 0,
        "fallback_events": fallback_manager.fallback_events,
        "model_status": fallback_manager.model_status,
        "final_models_by_chunk": final_models_by_chunk,
        "model_usage_summary": model_usage_summary,
        "elapsed_seconds": elapsed_seconds,
        "translated_chunks": translated_count,
        "failed_chunks": failed_count,
        "total_chunks": total_chunks,
        "footnotes_batched": batch_footnotes and translate_footnotes,
        "cache_hits": cache_hits,
    }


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
    max_requests_per_model: Optional[int] = None,
    fallback_models: Optional[List[str]] = None,
    glossary: Optional[Dict[str, str]] = None,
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
        max_requests_per_model: Max API requests permitted per model per run (default: 7).
        fallback_models: Optional list of fallback model IDs to use.
        glossary: Optional dictionary of domain/user approved term mappings.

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
        os.environ["GEMINI_API_KEY"] = api_key.strip().strip("'\"")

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
    models_used: Set[str] = set()
    final_models_by_chunk: Dict[int, str] = {}

    # Initialize model fallback manager and terminology memory
    fallback_manager = ModelFallbackManager(
        primary_model=model_name,
        fallback_models=fallback_models,
        max_requests_per_model=max_requests_per_model,
    )
    terminology_memory = TerminologyMemory(initial_glossary=glossary)

    # Per-document-run in-memory caches
    chunk_cache: Dict[Tuple[str, str, str, Tuple], Tuple[str, List[Dict[str, Any]], str]] = {}
    footnote_cache: Dict[Tuple[str, str], str] = {}
    cache_hits = 0
    failed_chunk_ids: List[int] = []

    def _accumulate_usage(usage: Dict[str, Any]) -> None:
        nonlocal total_prompt_tokens, total_candidates_tokens
        m_used = usage.get("model_used")
        if m_used:
            models_used.add(m_used)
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
            exc = TranslationTimeoutError(
                f"Translation job timed out after {timeout_seconds} seconds."
            )
            result["translated_chunk_count"] = translated_count
            result["failed_chunk_count"] = failed_count
            result["failed_chunk_ids"] = list(failed_chunk_ids)
            result["success"] = False
            result["error"] = str(exc)
            result["api_usage"] = _build_api_usage_summary(
                fallback_manager=fallback_manager,
                total_prompt_tokens=total_prompt_tokens,
                total_candidates_tokens=total_candidates_tokens,
                models_used=models_used,
                final_models_by_chunk=final_models_by_chunk,
                failed_chunk_ids=failed_chunk_ids,
                translated_count=translated_count,
                failed_count=failed_count,
                total_chunks=total_chunks,
                batch_footnotes=batch_footnotes,
                translate_footnotes=translate_footnotes,
                cache_hits=cache_hits,
                start_time=start_time,
            )
            exc.partial_result = result
            raise exc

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
            if chunk.get("model_used"):
                final_models_by_chunk[chunk_id] = chunk["model_used"]
            continue

        text: str = chunk.get("text", "")
        context_prefix: str = chunk.get("context_prefix", "")

        # --- skip empty chunks ---
        if not text.strip():
            chunk["translated_text"] = ""
            chunk["translated_footnotes"] = []
            chunk["status"] = "skipped"
            chunk["translation_error"] = None
            chunk["model_used"] = "none"
            final_models_by_chunk[chunk_id] = "none"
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
            cached_body, cached_footnotes, cached_model = chunk_cache[chunk_cache_key]
            chunk["translated_text"] = cached_body
            chunk["translated_footnotes"] = copy.deepcopy(cached_footnotes)
            chunk["status"] = "success"
            chunk["translation_error"] = None
            chunk["model_used"] = cached_model
            chunk["usage"] = {
                "prompt_tokens": 0,
                "candidates_tokens": 0,
                "model_used": cached_model,
                "cached": True,
            }
            final_models_by_chunk[chunk_id] = cached_model
            translated_count += 1
            cache_hits += 1
            continue

        glossary_block = terminology_memory.format_prompt_block(text)

        try:
            if translate_footnotes and batch_footnotes and unique_footnotes:
                # Batch: body + footnotes in one API call
                translated_body, translated_footnotes_list, usage = _translate_body_with_footnotes(
                    client,
                    model_name,
                    text,
                    unique_footnotes,
                    context_prefix=context_prefix,
                    glossary_block=glossary_block,
                    fallback_manager=fallback_manager,
                )
                chunk["translated_text"] = translated_body
                chunk["translated_footnotes"] = translated_footnotes_list
            else:
                # Body only (footnotes handled separately below)
                translated_body, usage = _translate_text(
                    client,
                    model_name,
                    text,
                    context_prefix=context_prefix,
                    glossary_block=glossary_block,
                    fallback_manager=fallback_manager,
                )
                chunk["translated_text"] = translated_body
                chunk["translated_footnotes"] = []

            used_model = usage.get("model_used", model_name)
            chunk["model_used"] = used_model
            final_models_by_chunk[chunk_id] = used_model
            _accumulate_usage(usage)
            chunk["status"] = "success"
            chunk["translation_error"] = None
            chunk["usage"] = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "candidates_tokens": usage.get("candidates_tokens"),
                "model_used": used_model,
            }

            # Cache successful non-empty translations
            if translated_body:
                chunk_cache[chunk_cache_key] = (
                    translated_body,
                    copy.deepcopy(chunk.get("translated_footnotes", [])),
                    used_model,
                )

            print(
                f"[CHUNK_SUCCESS] Chunk #{chunk_id} translated successfully with model '{used_model}'.",
                file=sys.stderr,
            )

        except (TranslationRateLimitExceeded, ConnectionDroppedError, TranslationTimeoutError) as exc:
            # Preserve completed translations and raise with partial_result
            chunk["translated_text"] = ""
            chunk["status"] = "failed"
            chunk["translation_error"] = str(exc)
            failed_count += 1
            if chunk_id not in failed_chunk_ids:
                failed_chunk_ids.append(chunk_id)
            result["translated_chunk_count"] = translated_count
            result["failed_chunk_count"] = failed_count
            result["failed_chunk_ids"] = list(failed_chunk_ids)
            result["success"] = False
            result["error"] = str(exc)
            result["api_usage"] = _build_api_usage_summary(
                fallback_manager=fallback_manager,
                total_prompt_tokens=total_prompt_tokens,
                total_candidates_tokens=total_candidates_tokens,
                models_used=models_used,
                final_models_by_chunk=final_models_by_chunk,
                failed_chunk_ids=failed_chunk_ids,
                translated_count=translated_count,
                failed_count=failed_count,
                total_chunks=total_chunks,
                batch_footnotes=batch_footnotes,
                translate_footnotes=translate_footnotes,
                cache_hits=cache_hits,
                start_time=start_time,
            )
            exc.partial_result = result
            raise

        except Exception as exc:
            if _classify_error(exc) == "AUTH_ERROR":
                chunk["translated_text"] = ""
                chunk["status"] = "failed"
                chunk["translation_error"] = str(exc)
                failed_count += 1
                if chunk_id not in failed_chunk_ids:
                    failed_chunk_ids.append(chunk_id)
                result["translated_chunk_count"] = translated_count
                result["failed_chunk_count"] = failed_count
                result["failed_chunk_ids"] = list(failed_chunk_ids)
                result["success"] = False
                result["error"] = f"Authentication error: {exc}"
                result["api_usage"] = _build_api_usage_summary(
                    fallback_manager=fallback_manager,
                    total_prompt_tokens=total_prompt_tokens,
                    total_candidates_tokens=total_candidates_tokens,
                    models_used=models_used,
                    final_models_by_chunk=final_models_by_chunk,
                    failed_chunk_ids=failed_chunk_ids,
                    translated_count=translated_count,
                    failed_count=failed_count,
                    total_chunks=total_chunks,
                    batch_footnotes=batch_footnotes,
                    translate_footnotes=translate_footnotes,
                    cache_hits=cache_hits,
                    start_time=start_time,
                )
                exc.partial_result = result
                raise

            print(
                f"[CHUNK_TRANSLATION_FAILED] Chunk #{chunk_id} body failed: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            chunk["translated_text"] = ""
            chunk["status"] = "failed"
            chunk["translation_error"] = str(exc)
            failed_count += 1
            if chunk_id not in failed_chunk_ids:
                failed_chunk_ids.append(chunk_id)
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
                    fn_trans, fn_usage = _translate_footnote(
                        client,
                        model_name,
                        fn_text,
                        fallback_manager=fallback_manager,
                    )
                    _accumulate_usage(fn_usage)
                    if fn_trans:
                        footnote_cache[fn_cache_key] = fn_trans
                    translated_footnotes.append({
                        "footnote_id": fn_id,
                        "text": fn_text,
                        "translated_text": fn_trans,
                    })
                except (TranslationRateLimitExceeded, ConnectionDroppedError, TranslationTimeoutError) as exc:
                    chunk["status"] = "failed"
                    chunk["translation_error"] = str(exc)
                    failed_count += 1
                    if chunk_id not in failed_chunk_ids:
                        failed_chunk_ids.append(chunk_id)
                    result["translated_chunk_count"] = translated_count
                    result["failed_chunk_count"] = failed_count
                    result["failed_chunk_ids"] = list(failed_chunk_ids)
                    result["success"] = False
                    result["error"] = str(exc)
                    result["api_usage"] = _build_api_usage_summary(
                        fallback_manager=fallback_manager,
                        total_prompt_tokens=total_prompt_tokens,
                        total_candidates_tokens=total_candidates_tokens,
                        models_used=models_used,
                        final_models_by_chunk=final_models_by_chunk,
                        failed_chunk_ids=failed_chunk_ids,
                        translated_count=translated_count,
                        failed_count=failed_count,
                        total_chunks=total_chunks,
                        batch_footnotes=batch_footnotes,
                        translate_footnotes=translate_footnotes,
                        cache_hits=cache_hits,
                        start_time=start_time,
                    )
                    exc.partial_result = result
                    raise
                except Exception as exc:
                    if _classify_error(exc) == "AUTH_ERROR":
                        chunk["status"] = "failed"
                        chunk["translation_error"] = str(exc)
                        failed_count += 1
                        if chunk_id not in failed_chunk_ids:
                            failed_chunk_ids.append(chunk_id)
                        result["translated_chunk_count"] = translated_count
                        result["failed_chunk_count"] = failed_count
                        result["failed_chunk_ids"] = list(failed_chunk_ids)
                        result["success"] = False
                        result["error"] = f"Authentication error: {exc}"
                        result["api_usage"] = _build_api_usage_summary(
                            fallback_manager=fallback_manager,
                            total_prompt_tokens=total_prompt_tokens,
                            total_candidates_tokens=total_candidates_tokens,
                            models_used=models_used,
                            final_models_by_chunk=final_models_by_chunk,
                            failed_chunk_ids=failed_chunk_ids,
                            translated_count=translated_count,
                            failed_count=failed_count,
                            total_chunks=total_chunks,
                            batch_footnotes=batch_footnotes,
                            translate_footnotes=translate_footnotes,
                            cache_hits=cache_hits,
                            start_time=start_time,
                        )
                        exc.partial_result = result
                        raise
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

    # Build comprehensive API usage summary
    api_usage_summary = _build_api_usage_summary(
        fallback_manager=fallback_manager,
        total_prompt_tokens=total_prompt_tokens,
        total_candidates_tokens=total_candidates_tokens,
        models_used=models_used,
        final_models_by_chunk=final_models_by_chunk,
        failed_chunk_ids=failed_chunk_ids,
        translated_count=translated_count,
        failed_count=failed_count,
        total_chunks=total_chunks,
        batch_footnotes=batch_footnotes,
        translate_footnotes=translate_footnotes,
        cache_hits=cache_hits,
        start_time=start_time,
    )

    _print_translation_summary(api_usage_summary)

    result["translated_chunk_count"] = translated_count
    result["failed_chunk_count"] = failed_count
    result["failed_chunk_ids"] = list(failed_chunk_ids)
    result["success"] = (failed_count == 0)
    if failed_count > 0:
        result["error"] = f"{failed_count} chunk(s) failed translation: {failed_chunk_ids}"
    else:
        result["error"] = None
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

    reqs_str = ", ".join(f"{m}: {c}" for m, c in summary.get("requests_per_model", {}).items()) or "none"

    print(
        f"\n[TRANSLATION_SUMMARY]\n"
        f"  Chunks: {summary['translated_chunks']}/{summary['total_chunks']} translated, "
        f"{summary['failed_chunks']} failed\n"
        f"  Total API attempts: {summary['total_api_calls']}\n"
        f"  Requests per model: {reqs_str}\n"
        f"  Tokens: {tok_str}\n"
        f"  Fallback occurred: {summary.get('fallback_occurred', False)}\n"
        f"  Models used: {', '.join(summary['models_used']) or 'unknown'}\n"
        f"  Footnotes batched: {summary['footnotes_batched']}\n"
        f"  Cache hits: {summary.get('cache_hits', 0)}\n"
        f"  Elapsed: {summary['elapsed_seconds']}s\n",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Single-Request Translation Mode (experimental)
# ---------------------------------------------------------------------------

_SINGLE_REQUEST_MAX_INPUT_CHARS = 12000  # ~3000 tokens
_SINGLE_REQUEST_MIN_OUTPUT_TOKENS = 4096


def translate_document_single_request(
    chunked_doc: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Experimental: Translate an entire (short) document in one API call."""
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

    estimated_input_tokens = _estimate_tokens("\n\n".join(all_text_parts)) + 200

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

    missing_ids = [cid for cid in chunk_ids if cid not in translated_map]
    truncation_warning = None
    if missing_ids:
        truncation_warning = (
            f"Possible output truncation: {len(missing_ids)} chunks missing from response: "
            f"{missing_ids}. Do not treat this as a complete translation."
        )
        print(f"[TRUNCATION_WARNING] {truncation_warning}", file=sys.stderr)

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
