"""Reliable, observable access to the Qwen model on Hugging Face Inference Providers.

Every call returns an ``LLMResult`` that says plainly whether the model answered
(``ok``) and, if not, why (``category``). Nothing here raises to the caller and
nothing here pretends a failed call succeeded: the conversation layer uses
``ok`` to decide between live understanding and the labelled offline fallback.

Configuration (environment):

    HF_TOKEN            required for live inference (never logged)
    HF_MODEL            default ``Qwen/Qwen3.8-27B``
    HF_PROVIDER         Inference Provider name, default ``auto``
    HF_TIMEOUT          seconds per attempt, default 25
    HF_MAX_RETRIES      extra attempts for transient failures, default 2
    HF_JSON_MODE        ``1`` to send ``response_format={"type": "json_object"}``
    HF_REASONING_EFFORT ``none`` (default) | ``low`` | ``medium`` | ``high`` | ``default`` (send nothing).
                        Qwen is a reasoning model: left on, hidden reasoning eats the token budget
                        (empty or cut-off answers) and takes 10-90 s per call instead of 2-4 s.
    QATARONE_OFFLINE    ``1`` to disable inference entirely
    QATARONE_AI_REPLIES ``0`` to keep template replies (the model then only understands messages)

Logs contain provider, model, status, latency, error category and a request
id. They never contain the token or any message content.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import envfile

envfile.load()                       # a local, gitignored .env may hold HF_TOKEN; real environment variables win
log = logging.getLogger("qatarone.llm")

DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
TRANSIENT = {"timeout", "rate_limited", "unavailable", "network"}
#: What the user is told for each failure category (no internals, no token).
USER_MESSAGES = {
    "no_token": "Live AI is not configured (no HF_TOKEN). Using built-in language rules.",
    "disabled": "Live AI is switched off. Using built-in language rules.",
    "auth": "The Hugging Face token was rejected (401). Using built-in language rules.",
    "forbidden": "This token is not allowed to use the configured model or provider (403). Using built-in language rules.",
    "rate_limited": "The AI provider is rate-limiting requests (429). Using built-in language rules for now.",
    "timeout": "The AI model timed out. Using built-in language rules for this message.",
    "unavailable": "The configured model is not available from the provider right now. Using built-in language rules.",
    "not_found": "The configured model or provider was not found. Using built-in language rules.",
    "network": "The AI provider could not be reached. Using built-in language rules.",
    "bad_request": "The AI provider rejected the request. Using built-in language rules.",
    "malformed": "The AI model returned an unusable answer. Using built-in language rules for this message.",
    "unknown": "The AI model failed unexpectedly. Using built-in language rules for this message.",
}


@dataclass
class LLMConfig:
    model: str = DEFAULT_MODEL
    provider: str = "auto"
    timeout: float = 25.0
    max_retries: int = 2
    json_mode: bool = False
    max_tokens: int = 1500           # budget for structured calls; reasoning models spend part of it thinking
    extra_body: Optional[dict] = None   # provider-specific options
    reasoning_effort: str = "none"      # sent as extra_body.reasoning_effort unless "default"
    token: Optional[str] = field(default=None, repr=False)   # repr=False: never printed
    disabled: bool = False

    @classmethod
    def from_env(cls) -> "LLMConfig":
        def number(name, default, cast):
            try:
                return cast(os.getenv(name, default))
            except ValueError:
                return cast(default)
        try:
            extra = json.loads(os.getenv("HF_EXTRA_BODY") or "null")
        except ValueError:
            extra = None
        return cls(
            max_tokens=max(300, min(8000, number("HF_MAX_TOKENS", "1500", int))),
            extra_body=extra if isinstance(extra, dict) else None,
            reasoning_effort=(os.getenv("HF_REASONING_EFFORT") or "none").strip().lower() or "none",
            model=os.getenv("HF_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            provider=os.getenv("HF_PROVIDER", "auto").strip() or "auto",
            timeout=max(3.0, number("HF_TIMEOUT", "25", float)),
            max_retries=max(0, min(4, number("HF_MAX_RETRIES", "2", int))),
            json_mode=os.getenv("HF_JSON_MODE", "0") == "1",
            token=(os.getenv("HF_TOKEN") or "").strip() or None,
            disabled=os.getenv("QATARONE_OFFLINE", "0") == "1",
        )


@dataclass
class LLMResult:
    ok: bool
    data: Any = None                 # parsed + validated JSON for ``structured`` calls
    text: str = ""
    category: str = "ok"             # "ok" or a key of USER_MESSAGES
    http_status: Optional[int] = None
    latency_ms: int = 0
    attempts: int = 0
    repaired: bool = False
    request_id: str = ""
    provider: str = ""
    model: str = ""
    finish_reason: Optional[str] = None
    output_chars: int = 0
    #: Why a structured answer was rejected: "truncated" | "empty" | "not_json" | "schema". Never content.
    detail: str = ""

    @property
    def status(self) -> str:
        """``live`` | ``offline`` (never configured) | ``degraded`` (configured but failed)."""
        if self.ok:
            return "live"
        return "offline" if self.category in ("no_token", "disabled") else "degraded"

    @property
    def user_message(self) -> str:
        return "" if self.ok else USER_MESSAGES.get(self.category, USER_MESSAGES["unknown"])

    def public(self) -> dict:
        """Safe diagnostic record (no content, no token)."""
        return {"status": self.status, "category": self.category, "http_status": self.http_status,
                "latency_ms": self.latency_ms, "attempts": self.attempts, "repaired": self.repaired,
                "request_id": self.request_id, "provider": self.provider, "model": self.model,
                "finish_reason": self.finish_reason, "output_chars": self.output_chars, "detail": self.detail}


def classify_error(exc: BaseException) -> tuple[str, Optional[int]]:
    """Map any client/transport exception to (category, http_status)."""
    status = None
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    text = str(exc).lower()[:400]
    if status == 401:
        return "auth", status
    if status in (402, 403):
        return "forbidden", status
    if status == 404:
        return "not_found", status
    if status == 429:
        return "rate_limited", status
    if status in (408, 504) or "timeout" in name or "timed out" in text:
        return "timeout", status
    if status in (500, 502, 503) or "unavailable" in text or "overloaded" in text or "loading" in text:
        return "unavailable", status
    if status in (400, 422):
        if "not supported" in text or "no provider" in text or "does not exist" in text:
            return "not_found", status
        return "bad_request", status
    if "connect" in name or "network" in name or isinstance(exc, (ConnectionError, OSError)):
        return "network", status
    if "not supported" in text or "no provider" in text or "provider" in text and "available" in text:
        return "not_found", status
    return "unknown", status


def parse_json(raw: Any) -> Any:
    """Extract one JSON object from model text (handles <think> blocks and code fences)."""
    if not raw:
        raise ValueError("empty response")
    text = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S) if "</think>" in text else text
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


class QwenClient:
    """Thin, retrying wrapper around ``huggingface_hub.InferenceClient`` chat completions."""

    def __init__(self, config: Optional[LLMConfig] = None, sleep: Callable[[float], None] = time.sleep):
        self.config = config or LLMConfig.from_env()
        self._sleep = sleep
        self._client = None
        self._clients: dict[float, Any] = {}        # one HTTP client per timeout value
        self._call = threading.local()
        self._plain = False               # True once a provider rejected the reasoning option
        self.last: Optional[LLMResult] = None
        self.health: Optional[LLMResult] = None

    # ------------------------------------------------------------------ plumbing
    @property
    def configured(self) -> bool:
        return bool(self.config.token) and not self.config.disabled

    def _result(self, **kw) -> LLMResult:
        result = LLMResult(provider=self.config.provider, model=self.config.model, **kw)
        self.last = result
        level = logging.INFO if result.ok else logging.DEBUG if result.category in ("no_token", "disabled") else logging.WARNING
        log.log(level, "llm_call request_id=%s provider=%s model=%s status=%s category=%s http=%s latency_ms=%s attempts=%s "
                       "repaired=%s finish=%s output_chars=%s detail=%s",
                result.request_id, result.provider, result.model, result.status, result.category,
                result.http_status, result.latency_ms, result.attempts, result.repaired, result.finish_reason,
                result.output_chars, result.detail or "-")
        return result

    def _raw_client(self):
        timeout = getattr(self._call, "timeout", None) or self.config.timeout
        if self._client is not None:                 # injected (tests) or the default-timeout client
            if timeout == self.config.timeout or not self._clients:
                return self._client
        if timeout not in self._clients:
            from huggingface_hub import InferenceClient
            self._clients[timeout] = InferenceClient(provider=self.config.provider, api_key=self.config.token, timeout=timeout)
            if timeout == self.config.timeout:
                self._client = self._clients[timeout]
        return self._clients[timeout]

    def quick_timeout(self) -> Optional[float]:
        """Per-attempt limit for short answers. With reasoning off a healthy call takes 1-5 s, so a call that
        hangs is abandoned early and retried instead of holding the user for the full timeout."""
        fast = self.config.reasoning_effort == "none" and not self._plain
        return min(self.config.timeout, 12.0) if fast else None

    def _complete(self, messages: list[dict], max_tokens: int, json_mode: bool) -> str:
        kwargs: dict[str, Any] = dict(model=self.config.model, messages=messages, temperature=0, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        extra = dict(self.config.extra_body or {})
        if self.config.reasoning_effort != "default" and not self._plain:
            extra.setdefault("reasoning_effort", self.config.reasoning_effort)
        if extra:
            kwargs["extra_body"] = extra
        response = self._raw_client().chat.completions.create(**kwargs)
        choice = response.choices[0]
        self._finish_reason = getattr(choice, "finish_reason", None)
        return choice.message.content or ""

    # ------------------------------------------------------------------ public API
    def chat(self, messages: list[dict], max_tokens: int = 500, json_mode: bool = False,
             request_id: Optional[str] = None, max_retries: Optional[int] = None, timeout: Optional[float] = None) -> LLMResult:
        """One completion with bounded retry + exponential backoff for transient failures."""
        retries = self.config.max_retries if max_retries is None else max_retries
        request_id = request_id or uuid.uuid4().hex[:12]
        if self.config.disabled:
            return self._result(ok=False, category="disabled", request_id=request_id)
        if not self.config.token:
            return self._result(ok=False, category="no_token", request_id=request_id)
        started = time.monotonic()
        category, status, attempts = "unknown", None, 0
        use_json = json_mode
        attempt = 0                       # counts transient failures only; dropping an unsupported option is free
        while True:
            attempts += 1
            try:
                self._finish_reason = None
                self._call.timeout = timeout
                text = self._complete(messages, max_tokens, use_json)
                return self._result(ok=True, text=text, attempts=attempts, request_id=request_id,
                                    finish_reason=self._finish_reason, output_chars=len(text),
                                    latency_ms=int((time.monotonic() - started) * 1000))
            except Exception as exc:  # classified below; never re-raised to the UI
                category, status = classify_error(exc)
                if category == "bad_request" and use_json:
                    use_json = False          # provider may not support response_format; retry once without it
                    continue
                if category == "bad_request" and self.config.reasoning_effort != "default" and not self._plain:
                    self._plain = True        # this provider does not accept reasoning_effort; go on without it
                    log.warning("llm_option_rejected option=reasoning_effort request_id=%s", request_id)
                    continue
                if category not in TRANSIENT or attempt >= retries:
                    break
                self._sleep(min(8.0, 0.6 * (2 ** attempt)))
                attempt += 1
        return self._result(ok=False, category=category, http_status=status, attempts=attempts,
                            request_id=request_id, latency_ms=int((time.monotonic() - started) * 1000))

    @staticmethod
    def _check(result: LLMResult, validate: Callable[[Any], Any]) -> tuple[Any, str, str]:
        """Parse + validate one answer. Returns ``(data, detail, reason)``; ``detail`` is empty on success."""
        if not result.text.strip():
            return None, "truncated" if result.finish_reason == "length" else "empty", "the reply was empty"
        try:
            parsed = parse_json(result.text)
        except ValueError:
            return None, "truncated" if result.finish_reason == "length" else "not_json", "the reply was not a JSON object"
        try:
            return validate(parsed), "", ""
        except (ValueError, TypeError, KeyError) as problem:
            return None, "schema", str(problem)[:200]

    def structured(self, system: str, user: str, validate: Callable[[Any], Any], max_tokens: Optional[int] = None,
                   request_id: Optional[str] = None) -> LLMResult:
        """JSON completion → ``validate`` → at most ONE further round-trip if the output is unusable.

        * cut off by the token limit (reasoning models can spend the budget thinking): ask again with a
          larger budget;
        * otherwise malformed: show the model its answer and the reason, and ask for a corrected object.

        ``validate`` returns the cleaned value or raises ``ValueError`` with a short reason.
        """
        request_id = request_id or uuid.uuid4().hex[:12]
        max_tokens = max_tokens or self.config.max_tokens
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        result = self.chat(messages, max_tokens=max_tokens, json_mode=self.config.json_mode, timeout=self.quick_timeout(), request_id=request_id)
        if not result.ok:
            return result
        total_latency, attempts = result.latency_ms, result.attempts
        result.data, detail, reason = self._check(result, validate)
        if not detail:
            return result
        log.warning("llm_retry request_id=%s detail=%s finish=%s output_chars=%s", request_id, detail,
                    result.finish_reason, result.output_chars)
        if detail in ("truncated", "empty"):
            second = self.chat(messages, max_tokens=min(8000, max_tokens * 3), json_mode=self.config.json_mode, timeout=self.quick_timeout(),
                               request_id=request_id)
        else:
            repair = messages + [
                {"role": "assistant", "content": result.text[:2000]},
                {"role": "user", "content": "Your previous reply was not valid for the required JSON schema "
                                            f"({reason}). Reply again with ONLY the corrected JSON object."}]
            second = self.chat(repair, max_tokens=max_tokens, json_mode=self.config.json_mode, timeout=self.quick_timeout(), request_id=request_id)
        second.latency_ms += total_latency
        second.attempts += attempts
        if not second.ok:
            return second
        second.data, detail, _ = self._check(second, validate)
        if not detail:
            second.repaired = True
            return second
        return self._result(ok=False, category="malformed", attempts=second.attempts, request_id=request_id,
                            latency_ms=second.latency_ms, finish_reason=second.finish_reason,
                            output_chars=second.output_chars, detail=detail)

    def health_check(self) -> LLMResult:
        """Cheap round-trip used at startup and by the status badge."""
        saved = self.config.max_retries
        self.config.max_retries = 0
        try:
            result = self.chat([{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=8)
        finally:
            self.config.max_retries = saved
        self.health = result
        return result


_CLIENT: Optional[QwenClient] = None


def get_client() -> QwenClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = QwenClient()
    return _CLIENT


def set_client(client: Optional[QwenClient]) -> None:
    """Swap the process-wide client (tests, or after changing environment)."""
    global _CLIENT
    _CLIENT = client
