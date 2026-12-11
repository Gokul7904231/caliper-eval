"""Dual-provider OpenAI-compatible client with model routing, retries, and JSONL tracing."""

from __future__ import annotations

import json
import os
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_PRIMARY_MODEL = "deepseek/deepseek-v4.1-flash:free"
DEFAULT_SECONDARY_MODEL = "amazon/ergo-1.0:free"
DEFAULT_TRACE_PATH = Path("results/traces.jsonl")
DEFAULT_TIMEOUT_SECONDS = 90.0
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}

T = TypeVar("T", bound=BaseModel)


class ProviderConfig(BaseModel):
    """Connection settings for one OpenAI-compatible provider."""

    name: str
    model: str
    base_url: str
    api_key: str


class TraceRecord(BaseModel):
    """Structured JSONL observability record emitted for every LLM invocation."""

    trace_id: str
    timestamp_utc: str
    task_type: str
    rubric_version: str | None
    model: str
    temperature: float
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    parsed_output: dict[str, Any]


_ALT_SCORE_KEYS = ("rating", "grade", "value", "points")


def _coerce_score_value(raw: Any) -> int | None:
    """Coerce numeric string or number to an integer clamped to [0, 3]."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = int(round(raw))
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            val = int(round(float(cleaned)))
        except ValueError:
            return None
    else:
        return None
    return max(0, min(3, val))


def _normalize_judge_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize JudgePayload dimension dicts: recover alt score keys and coerce strings."""
    normalized = dict(payload)
    for key, val in list(normalized.items()):
        if not isinstance(val, dict):
            continue
        dim = dict(val)
        raw_score = dim.get("score")
        if raw_score is None:
            for alt_key in _ALT_SCORE_KEYS:
                if alt_key in dim and dim[alt_key] is not None:
                    raw_score = dim[alt_key]
                    break
        coerced = _coerce_score_value(raw_score)
        if coerced is not None:
            dim["score"] = coerced
        normalized[key] = dim
    return normalized


class EmptyChoicesError(RuntimeError):
    """Raised when a gateway returns a response with missing or empty `choices`."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def get_provider_configs() -> tuple[ProviderConfig, ProviderConfig]:
    """Resolve primary and secondary provider configurations from environment variables."""
    primary_model = (
        os.getenv("PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL).strip() or DEFAULT_PRIMARY_MODEL
    )
    primary_base_url = (
        os.getenv("PRIMARY_BASE_URL", OPENROUTER_BASE_URL).strip() or OPENROUTER_BASE_URL
    )
    # Keep OPENROUTER_API_KEY as an optional fallback only when PRIMARY_API_KEY is unset.
    primary_api_key = (
        os.getenv("PRIMARY_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
    )

    secondary_model = (
        os.getenv("SECONDARY_MODEL", DEFAULT_SECONDARY_MODEL).strip() or DEFAULT_SECONDARY_MODEL
    )
    secondary_base_url = os.getenv("SECONDARY_BASE_URL", "").strip() or primary_base_url
    secondary_api_key = os.getenv("SECONDARY_API_KEY", "").strip()
    if not secondary_api_key and secondary_base_url == primary_base_url:
        secondary_api_key = primary_api_key

    primary = ProviderConfig(
        name="primary",
        model=primary_model,
        base_url=primary_base_url,
        api_key=primary_api_key,
    )
    secondary = ProviderConfig(
        name="secondary",
        model=secondary_model,
        base_url=secondary_base_url,
        api_key=secondary_api_key,
    )
    return primary, secondary


def get_model_names() -> tuple[str, str]:
    """Return `(primary_model, secondary_model)` resolved from environment variables."""
    primary, secondary = get_provider_configs()
    return primary.model, secondary.model


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output, stripping markdown code fences when present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
    return parsed


def _describe_empty_response(response: Any, model: str, base_url: str) -> EmptyChoicesError:
    """Inspect a malformed/empty gateway response and classify transient vs permanent failure."""
    error_payload = getattr(response, "error", None)
    if error_payload is None and hasattr(response, "model_extra") and isinstance(response.model_extra, dict):
        error_payload = response.model_extra.get("error") or response.model_extra
    if error_payload is None and isinstance(response, dict):
        error_payload = response.get("error") or response

    detail = repr(error_payload) if error_payload is not None else repr(response)
    lower = detail.lower()
    is_transient = any(
        token in lower
        for token in ("429", "502", "503", "504", "rate", "overloaded", "temporarily", "timeout")
    )
    return EmptyChoicesError(
        f"Provider returned empty/null choices for model '{model}' ({base_url}): {detail}",
        transient=is_transient,
    )


class DualProviderClient:
    """OpenAI-compatible client routing PRIMARY_MODEL and SECONDARY_MODEL to separate providers."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        primary_api_key: str | None = None,
        primary_base_url: str | None = None,
        primary_model: str | None = None,
        secondary_api_key: str | None = None,
        secondary_base_url: str | None = None,
        secondary_model: str | None = None,
        trace_path: str | Path = DEFAULT_TRACE_PATH,
        temperature: float = 0.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        request_timeout: float = DEFAULT_TIMEOUT_SECONDS,
        sdk_client: Any | None = None,
        sdk_clients: dict[str, Any] | None = None,
    ) -> None:
        env_primary, env_secondary = get_provider_configs()

        resolved_primary_base = (primary_base_url or base_url or env_primary.base_url).strip()
        resolved_primary_key = (
            primary_api_key
            if primary_api_key is not None
            else (api_key if api_key is not None else env_primary.api_key)
        ).strip()
        resolved_primary_model = (primary_model or env_primary.model).strip()

        resolved_secondary_base = (secondary_base_url or env_secondary.base_url).strip()
        resolved_secondary_key = (
            secondary_api_key if secondary_api_key is not None else env_secondary.api_key
        ).strip()
        if not resolved_secondary_key and resolved_secondary_base == resolved_primary_base:
            resolved_secondary_key = resolved_primary_key
        resolved_secondary_model = (secondary_model or env_secondary.model).strip()

        self.providers: dict[str, ProviderConfig] = {
            "primary": ProviderConfig(
                name="primary",
                model=resolved_primary_model,
                base_url=resolved_primary_base,
                api_key=resolved_primary_key,
            ),
            "secondary": ProviderConfig(
                name="secondary",
                model=resolved_secondary_model,
                base_url=resolved_secondary_base,
                api_key=resolved_secondary_key,
            ),
        }
        self.primary_model = resolved_primary_model
        self.secondary_model = resolved_secondary_model

        self._clients: dict[str, Any] = {}
        if sdk_clients:
            self._clients.update(sdk_clients)
        self._fallback_sdk_client = sdk_client

        if (
            sdk_client is None
            and not sdk_clients
            and not self.providers["primary"].api_key
            and not self.providers["secondary"].api_key
        ):
            raise ValueError(
                "PRIMARY_API_KEY (or fallback OPENROUTER_API_KEY) is not set. "
                "Add it to .env or pass primary_api_key explicitly."
            )

        self.trace_path = Path(trace_path)
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.request_timeout = request_timeout

    def resolve_provider(self, model: str) -> ProviderConfig:
        """Return the `ProviderConfig` responsible for `model`."""
        if model == self.primary_model:
            return self.providers["primary"]
        if model == self.secondary_model:
            return self.providers["secondary"]
        return self.providers["primary"]

    def _get_sdk_client(self, model: str) -> Any:
        provider = self.resolve_provider(model)
        if model in self._clients:
            return self._clients[model]
        if provider.name in self._clients:
            return self._clients[provider.name]
        if self._fallback_sdk_client is not None:
            return self._fallback_sdk_client

        if not provider.api_key:
            env_var = "PRIMARY_API_KEY" if provider.name == "primary" else "SECONDARY_API_KEY"
            raise ValueError(
                f"{env_var} is not set for {provider.name} model '{model}' "
                f"(base_url={provider.base_url})."
            )

        client = OpenAI(
            api_key=provider.api_key,
            base_url=provider.base_url,
            timeout=self.request_timeout,
            max_retries=0,
        )
        self._clients[provider.name] = client
        return client

    def _is_transient_error(self, exc: Exception) -> bool:
        if isinstance(exc, EmptyChoicesError):
            return exc.transient
        if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in TRANSIENT_STATUS_CODES
        return False

    def _append_trace(self, record: TraceRecord) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def _create_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, Any]:
        sdk_client = self._get_sdk_client(model)
        provider = self.resolve_provider(model)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = sdk_client.chat.completions.create(**kwargs)
                choices = getattr(response, "choices", None)
                if not choices:
                    raise _describe_empty_response(response, model, provider.base_url)
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None)
                if content is None:
                    raise EmptyChoicesError(
                        f"Provider returned null message.content for model '{model}' ({provider.base_url}).",
                        transient=True,
                    )
                return str(content).strip(), response
            except Exception as exc:
                last_error = exc
                # Some OpenAI-compatible routes reject response_format=json_object.
                if (
                    json_mode
                    and isinstance(exc, APIStatusError)
                    and exc.status_code == 400
                    and "response_format" in str(exc).lower()
                ):
                    kwargs.pop("response_format", None)
                    json_mode = False
                    continue

                if attempt >= self.max_retries or not self._is_transient_error(exc):
                    raise
                delay = self.base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(delay)

        assert last_error is not None
        raise last_error

    def _record_trace(
        self,
        *,
        task_type: str,
        rubric_version: str | None,
        model: str,
        temperature: float,
        latency_ms: float,
        response: Any,
        parsed_output: dict[str, Any],
    ) -> TraceRecord:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        trace = TraceRecord(
            trace_id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            task_type=task_type,
            rubric_version=rubric_version,
            model=model,
            temperature=temperature,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            parsed_output=parsed_output,
        )
        self._append_trace(trace)
        return trace

    def chat_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_model: type[T],
        task_type: str,
        rubric_version: str | None = None,
        temperature: float | None = None,
    ) -> tuple[T, TraceRecord]:
        """Execute a JSON-mode chat completion, validate with Pydantic, and log trace."""
        temp = self.temperature if temperature is None else temperature
        start = time.perf_counter()
        raw_content, response = self._create_completion(
            model=model,
            messages=messages,
            temperature=temp,
            json_mode=True,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        try:
            payload = _extract_json_payload(raw_content)
            if response_model.__name__ == "JudgePayload":
                payload = _normalize_judge_payload(payload)
            parsed_model = response_model.model_validate(payload)
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            if response_model.__name__ == "JudgePayload":
                retry_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON was invalid or missing `score` on one or more "
                            "dimensions. Return ONLY valid JSON where EVERY dimension object "
                            '(`specificity_impact`, `structured_storytelling`, '
                            '`ownership_awareness`, `epistemic_calibration`) includes '
                            '`"score": <int 0..3>`.'
                        ),
                    },
                ]
                retry_start = time.perf_counter()
                retry_raw, retry_response = self._create_completion(
                    model=model,
                    messages=retry_messages,
                    temperature=temp,
                    json_mode=True,
                )
                latency_ms = round((time.perf_counter() - retry_start) * 1000.0, 2)
                try:
                    retry_payload = _normalize_judge_payload(_extract_json_payload(retry_raw))
                    parsed_model = response_model.model_validate(retry_payload)
                    response = retry_response
                except (json.JSONDecodeError, ValueError, ValidationError) as retry_exc:
                    self._record_trace(
                        task_type=f"{task_type}_validation_error",
                        rubric_version=rubric_version,
                        model=model,
                        temperature=temp,
                        latency_ms=latency_ms,
                        response=retry_response,
                        parsed_output={"raw_content": retry_raw, "error": str(retry_exc)},
                    )
                    raise ValueError(
                        f"Failed to parse structured {response_model.__name__} from model {model} "
                        f"after retry: {retry_exc}"
                    ) from retry_exc
            else:
                raise ValueError(
                    f"Failed to parse structured {response_model.__name__} from model {model}: {exc}"
                ) from exc

        trace = self._record_trace(
            task_type=task_type,
            rubric_version=rubric_version,
            model=model,
            temperature=temp,
            latency_ms=latency_ms,
            response=response,
            parsed_output=parsed_model.model_dump(),
        )
        return parsed_model, trace

    def chat_text(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        task_type: str,
        rubric_version: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TraceRecord]:
        """Execute a plain-text chat completion and log its structured trace."""
        temp = self.temperature if temperature is None else temperature
        start = time.perf_counter()
        text, response = self._create_completion(
            model=model,
            messages=messages,
            temperature=temp,
            json_mode=False,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        trace = self._record_trace(
            task_type=task_type,
            rubric_version=rubric_version,
            model=model,
            temperature=temp,
            latency_ms=latency_ms,
            response=response,
            parsed_output={"text": text},
        )
        return text, trace


OpenRouterClient = DualProviderClient


def create_client(
    trace_path: str | Path = DEFAULT_TRACE_PATH,
    temperature: float = 0.0,
) -> DualProviderClient:
    """Create a `DualProviderClient` configured from `.env`."""
    return DualProviderClient(trace_path=trace_path, temperature=temperature)
