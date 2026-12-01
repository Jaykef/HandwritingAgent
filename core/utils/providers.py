from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from PIL import Image

default_models: dict[str, str] = {
    "openai": "gpt-6.2-astra",
}
supported_providers = frozenset(default_models)
_LOGGER = logging.getLogger(__name__)

# OpenAI Responses API — reasoning models (https://platform.openai.com/docs/guides/reasoning)
_OPENAI_REASONING_ALLOWED = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
_OPENAI_REASONING_SKIP = frozenset({"skip", "false", "off", "no", "disable", "disabled"})
_OPENAI_TEXT_VERBOSITY_ALLOWED = frozenset({"low", "medium", "high"})


def _openai_reasoning(
    thinking_level: str | None = None, thinking_enabled: bool | None = None, model: str | None = None,
) -> dict[str, Any] | None:
    """
    Build the `reasoning` object for `client.responses.create`.
    Effort levels: none, minimal, low, medium, high, xhigh (model-dependent).
    Set OPENAI_REASONING_EFFORT=skip (or false/off) to omit `reasoning` entirely.
    Optional OPENAI_REASONING_SUMMARY=auto|detailed|concise for reasoning summaries (org verification may apply).
    """
    raw = str(thinking_level or os.getenv("OPENAI_REASONING_EFFORT", "") or "medium").strip().lower()
    if thinking_enabled is False:
        return None
    if not raw or raw in _OPENAI_REASONING_SKIP:
        return None
    allowed = _OPENAI_REASONING_ALLOWED
    if str(model or "").strip().lower().startswith(("gpt-5.6", "gpt-6.2")):
        allowed = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
    if raw not in allowed:
        raise ProviderError(
            f"Invalid OPENAI_REASONING_EFFORT={raw!r}. "
            f"Use one of: {', '.join(sorted(allowed))} "
            f"or one of: {', '.join(sorted(_OPENAI_REASONING_SKIP))} to disable."
        )
    out: dict[str, Any] = {"effort": raw}
    summary = os.getenv("OPENAI_REASONING_SUMMARY", "auto").strip().lower()
    if summary in ("auto", "detailed", "concise"):
        out["summary"] = summary
    return out


def _openai_build_text_param() -> dict[str, Any] | None:
    """Build optional Responses API text configuration."""
    raw = os.getenv("OPENAI_TEXT_VERBOSITY", "").strip().lower()
    if not raw:
        return None
    if raw not in _OPENAI_TEXT_VERBOSITY_ALLOWED:
        raise ProviderError(
            f"Invalid OPENAI_TEXT_VERBOSITY={raw!r}. Use one of: {', '.join(sorted(_OPENAI_TEXT_VERBOSITY_ALLOWED))}."
        )
    return {"verbosity": raw}


def _openai_tokens(requested: int, reasoning: dict[str, Any] | None) -> int:
    """Reasoning consumes output token budget; keep a floor so responses do not end incomplete mid-think."""
    req = max(1, int(requested))
    if not reasoning:
        return req
    if str(reasoning.get("effort") or "").lower() == "none":
        return req
    floor = int(os.getenv("OPENAI_REASONING_MIN_MAX_OUTPUT", "12000") or 12000)
    cap = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "0") or 0)
    out = max(req, max(256, floor))
    if cap > 0:
        out = min(out, cap)
    return out


def _openai_extract_output_text(response: Any) -> str:
    def value(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        try:
            return getattr(item, name, default)
        except (AttributeError, KeyError, TypeError):
            return default

    text = _clean_text(value(response, "output_text") or "")
    if not text:
        chunks = []
        for item in value(response, "output", []) or []:
            for content in value(item, "content", []) or []:
                piece = value(content, "text")
                if piece:
                    chunks.append(str(piece))
        text = _clean_text("\n".join(chunks))
    return text


def _openai_reasoning_summary(response: Any) -> str:
    def value(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        try:
            return getattr(item, name, default)
        except (AttributeError, KeyError, TypeError):
            return default

    summaries = []
    for item in value(response, "output", []) or []:
        if str(value(item, "type", "")).lower() != "reasoning":
            continue
        for summary in value(item, "summary", []) or []:
            text = str(value(summary, "text", "") or "").strip()
            if text:
                summaries.append(text)
    return _clean_text("\n".join(summaries))


def _openai_has_temperature(model: str | None) -> bool:
    """
    GPT-5 reasoning models may reject sampling params like `temperature`.
    Keep this conservative and omit `temperature` for gpt-5* ids.
    """
    m = str(model or "").strip().lower()
    if not m:
        return True
    if m.startswith(("gpt-5", "gpt-6")):
        return False
    return True


def _openai_client(api_key: str) -> Any:
    try:
        return OpenAI(api_key=api_key)
    except TypeError as exc:
        raise ProviderError(
            "OpenAI SDK is too old or incompatible with the installed HTTP client. Run: pip install -U 'openai>=2.44.0'"
        ) from exc


def _openai_raise_if_incomplete(response: Any, text: str) -> None:
    status = getattr(response, "status", None) or ""
    if str(status).lower() != "incomplete":
        return
    detail = getattr(response, "incomplete_details", None)
    reason = getattr(detail, "reason", None) if detail is not None else None
    if not text:
        raise ProviderError(
            "OpenAI response incomplete (no visible text). "
            f"reason={reason or 'unknown'}. "
            "Raise OPENAI_REASONING_MIN_MAX_OUTPUT or OPENAI_MAX_OUTPUT_TOKENS; see README (OpenAI reasoning)."
        )


def models() -> dict[str, str]:
    return {"openai": os.getenv("OPENAI_MODEL", "").strip() or default_models["openai"]}


def available(provider: str) -> bool:
    return provider.strip().lower() == "openai" and bool(os.getenv("OPENAI_API_KEY", "").strip())


def get_provider(provider: str | None = None, *, require_key: bool = False) -> str:
    selected = (provider or "openai").strip().lower()
    if selected not in supported_providers:
        raise ValueError(f"Provider must be one of: {', '.join(sorted(supported_providers))}.")
    if require_key and not available(selected):
        raise RuntimeError(f"Provider key is not available for '{selected}'.")
    return selected


def _resize_image(data_url: str, *, max_longest: int, max_pixels: int) -> str:
    prefix, sep, payload = data_url.partition(",")
    if not sep or not prefix.startswith("data:image/"):
        return data_url
    try:
        raw = base64.b64decode(payload)
    except Exception:
        return data_url
    try:
        img = Image.open(BytesIO(raw))
    except Exception:
        return data_url
    width, height = img.size
    if width <= 0 or height <= 0:
        return data_url
    scale = min(
        1.0,
        float(max_longest) / float(max(width, height)),
        (float(max_pixels) / float(width * height)) ** 0.5 if width * height > 0 else 1.0,
    )
    if scale >= 0.999:
        return data_url
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    try:
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    except Exception:
        try:
            resized = img.resize((new_w, new_h), Image.LANCZOS)
        except Exception:
            return data_url
    out = BytesIO()
    save_kwargs: dict[str, Any] = {}
    has_alpha = "A" in str(getattr(resized, "mode", ""))
    mime = "image/png" if has_alpha else "image/jpeg"
    fmt = "PNG" if has_alpha else "JPEG"
    if fmt == "JPEG":
        if resized.mode not in {"RGB", "L"}:
            resized = resized.convert("RGB")
        save_kwargs.update({"quality": 95, "optimize": True})
    resized.save(out, format=fmt, **save_kwargs)
    return f"data:{mime};base64,{base64.b64encode(out.getvalue()).decode('ascii')}"


@dataclass
class ProviderResponse:
    provider: str
    model: str
    text: str
    thinking: str = ""
    reasoning_tokens: int | None = None
    raw_response: dict[str, Any] | None = None


class ProviderError(RuntimeError):
    pass


_PROVIDER_RESPONSE_TRACE_LOCK = threading.RLock()
_PROVIDER_RESPONSE_TRACE: list[dict[str, Any]] | None = []


def _trace() -> list[dict[str, Any]]:
    """Return the response buffer while its lock is held."""
    global _PROVIDER_RESPONSE_TRACE
    if not isinstance(_PROVIDER_RESPONSE_TRACE, list):
        _PROVIDER_RESPONSE_TRACE = []
    return _PROVIDER_RESPONSE_TRACE


def clear_trace() -> None:
    """Clear successful provider responses recorded in this process."""
    with _PROVIDER_RESPONSE_TRACE_LOCK:
        _trace().clear()


def get_trace(*, clear: bool = False) -> list[dict[str, Any]]:
    """Return serialisable provider responses; tracing never affects generation."""
    with _PROVIDER_RESPONSE_TRACE_LOCK:
        trace = _trace()
        items = [dict(item) for item in trace if isinstance(item, dict)]
        if clear:
            trace.clear()
    return items


def take_trace() -> list[dict[str, Any]]:
    """Return and clear the recorded responses."""
    return get_trace(clear=True)


def _thinking_parts(response: Any) -> list[str]:
    fragments: list[str] = []
    thinking = str(getattr(response, "thinking", "") or "").strip()
    if thinking:
        fragments.append(thinking)
    raw_response = getattr(response, "raw_response", None)
    if isinstance(raw_response, dict):
        for key in ("reasoning_content", "thinking", "reasoning"):
            value = raw_response.get(key)
            if isinstance(value, str) and value.strip():
                fragments.append(value.strip())
    return fragments


def _warn_thinking(*, response: Any, suppress_reasoning: bool = False) -> None:
    """Report reasoning only when a no-thinking run unexpectedly returns it."""
    if not suppress_reasoning:
        return
    fragments = _thinking_parts(response)
    if not fragments:
        return
    joined = " | ".join(
        fragment.replace("\n", " ").strip()[:1800] for fragment in fragments if str(fragment or "").strip()
    )
    if joined:
        _LOGGER.warning("[suppressed-thinking verification] %s", joined)


def _record(response: ProviderResponse, *, suppress_reasoning: bool = False) -> ProviderResponse:
    """Record provider output best-effort; telemetry must never fail generation."""
    try:
        _warn_thinking(response=response, suppress_reasoning=suppress_reasoning)
        item: dict[str, Any] = {
            "provider": str(response.provider or ""),
            "model": str(response.model or ""),
            "text": str(response.text or ""),
            "thinking": str(response.thinking or ""),
            "raw_reasoning_content": str(response.thinking or ""),
            "reasoning_tokens": response.reasoning_tokens,
        }
        if response.raw_response is not None:
            item["raw_response"] = response.raw_response
        with _PROVIDER_RESPONSE_TRACE_LOCK:
            _trace().append(item)
    except Exception:
        pass
    return response


def _require_key(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ProviderError(f"Missing API key: {name}")
    return value


def _clean_text(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            end = len(lines)
            for i in range(len(lines) - 1, 0, -1):
                if lines[i].strip().startswith("```"):
                    end = i
                    break
            cleaned = "\n".join(lines[1:end]).strip()
    return cleaned


def _openai_complete(
    prompt: str,
    system: str | None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> ProviderResponse:
    api_key = _require_key("OPENAI_API_KEY")
    client = _openai_client(api_key)
    use_model = model or models()["openai"]
    reasoning = _openai_reasoning(thinking_level, thinking_enabled, use_model)
    text_config = _openai_build_text_param()
    attempts = 0
    last_response: Any = None
    last_text = ""
    while attempts < 3:
        attempts += 1
        max_out = _openai_tokens(int(max_tokens), reasoning)
        kwargs: dict[str, Any] = {"model": use_model, "input": prompt, "max_output_tokens": max_out}
        if _openai_has_temperature(use_model):
            kwargs["temperature"] = float(temperature)
        if system:
            kwargs["instructions"] = system
        if reasoning:
            kwargs["reasoning"] = reasoning
        if text_config:
            kwargs["text"] = text_config

        response = client.responses.create(**kwargs)
        text = _openai_extract_output_text(response)
        last_response = response
        last_text = text
        _openai_raise_if_incomplete(response, text)
        if text:
            return ProviderResponse(provider="openai", model=use_model, text=text, thinking=_openai_reasoning_summary(response))
        break

    _openai_raise_if_incomplete(last_response, last_text)
    raise ProviderError("OpenAI response did not contain text output.")


def _image_to_data_url(image: Any) -> str:
    if isinstance(image, str):
        raw = image.strip()
        if raw.startswith("data:image/"):
            return raw
        path = Path(raw).expanduser()
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
    if not isinstance(image, dict):
        raise ProviderError("`image` must be a path, data URL, or object.")
    data_url = str(image.get("data_url", "") or "").strip()
    if data_url.startswith("data:image/"):
        return data_url
    b64 = str(image.get("base64", "") or "").strip()
    if b64:
        mime = str(image.get("type", "") or "").strip() or "image/png"
        if not mime.startswith("image/"):
            mime = "image/png"
        return f"data:{mime};base64,{b64}"
    path = str(image.get("path", "") or "").strip()
    if path:
        file_path = Path(path).expanduser()
        mime = str(image.get("type", "") or "").strip()
        if not mime.startswith("image/"):
            mime = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(file_path.read_bytes()).decode('ascii')}"
    raise ProviderError("`image` must include `data_url`, `base64`, or `path`.")


def _image_items(image: Any) -> list[Any]:
    if isinstance(image, (list, tuple)):
        return list(image)
    return [image]


def _openai_vision_detail() -> str:
    raw = (
        os.getenv("OPENAI_VISION_DETAIL", "").strip().lower()
        or os.getenv("OPENAI_IMAGE_DETAIL", "").strip().lower()
        or "high"
    )
    if raw not in {"low", "high", "auto"}:
        return "high"
    return raw


def _openai_image_to_input_item(image: Any) -> dict[str, Any]:
    detail = _openai_vision_detail()
    data_url = _image_to_data_url(image)
    # OpenAI vision docs note that `low` uses a 512x512 version, while higher-fidelity
    # modes use larger resized inputs. We pre-resize locally to cut upload size and latency.
    if detail == "low":
        data_url = _resize_image(data_url, max_longest=512, max_pixels=512 * 512)
    else:
        data_url = _resize_image(data_url, max_longest=2048, max_pixels=2048 * 2048)
    return {"type": "input_image", "image_url": data_url, "detail": detail}


def _openai_complete_image(
    prompt: str,
    system: str | None,
    model: str | None,
    image: Any,
    max_tokens: int | None,
    temperature: float,
    response_mime_type: str | None = None,
    response_json_schema: Any = None,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> ProviderResponse:
    api_key = _require_key("OPENAI_API_KEY")
    client = _openai_client(api_key)
    use_model = model or models()["openai"]
    content = [{"type": "input_text", "text": prompt}]
    for item in _image_items(image):
        content.append(_openai_image_to_input_item(item))
    reasoning = _openai_reasoning(thinking_level, thinking_enabled, use_model)
    text_config = _openai_build_text_param()
    attempts = 0
    last_response: Any = None
    last_text = ""
    while attempts < 3:
        attempts += 1
        kwargs: dict[str, Any] = {
            "model": use_model,
            "instructions": system or None,
            "input": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
        }
        if _openai_has_temperature(use_model):
            kwargs["temperature"] = float(temperature)
        if text_config:
            kwargs["text"] = text_config
        if reasoning:
            kwargs["reasoning"] = reasoning
            kwargs["max_output_tokens"] = _openai_tokens(int(max_tokens or 8192), reasoning)
        elif max_tokens is not None:
            kwargs["max_output_tokens"] = int(max_tokens)

        response = client.responses.create(**kwargs)
        text = _openai_extract_output_text(response)
        last_response = response
        last_text = text
        _openai_raise_if_incomplete(response, text)
        if text:
            return ProviderResponse(provider="openai", model=use_model, text=text, thinking=_openai_reasoning_summary(response))
        break

    _openai_raise_if_incomplete(last_response, last_text)
    raise ProviderError("OpenAI image response did not contain text output.")


def complete_text(
    provider: str,
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.2,
    retries: int = 2,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
    suppress_reasoning: bool = False,
) -> ProviderResponse:
    provider_norm = (provider or "").strip().lower()
    if provider_norm not in supported_providers:
        raise ProviderError(f"Unsupported provider. Use one of: {', '.join(sorted(supported_providers))}")
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            temp = max(0.0, float(temperature) - (0.05 * attempt))
            response = _openai_complete(prompt, system, model, max_tokens, temp, thinking_level, thinking_enabled)
            return _record(response, suppress_reasoning=suppress_reasoning)
        except ProviderError as exc:
            last_error = exc
            if "Missing API key" in str(exc) or "Unsupported provider" in str(exc):
                raise
            if attempt < retries:
                time.sleep(min(2.0, 0.3 + (0.25 * attempt)))
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2.0, 0.3 + (0.25 * attempt)))

    raise ProviderError(f"Provider call failed after {retries + 1} attempts: {last_error}")


def complete_image(
    provider: str,
    prompt: str,
    image: Any,
    attachments: Any = None,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = 512,
    temperature: float = 0.2,
    retries: int = 1,
    response_mime_type: str | None = None,
    response_json_schema: Any = None,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
    suppress_reasoning: bool = False,
) -> ProviderResponse:
    provider_norm = (provider or "").strip().lower()
    if provider_norm not in supported_providers:
        raise ProviderError(f"Unsupported provider. Use one of: {', '.join(sorted(supported_providers))}")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            temp = max(0.0, float(temperature) - (0.05 * attempt))
            response = _openai_complete_image(
                prompt,
                system,
                model,
                image,
                max_tokens,
                temp,
                response_mime_type,
                response_json_schema,
                thinking_level,
                thinking_enabled,
            )
            return _record(response, suppress_reasoning=suppress_reasoning)
        except ProviderError as exc:
            last_error = exc
            if "Missing API key" in str(exc) or "Unsupported provider" in str(exc):
                raise
            if attempt < retries:
                time.sleep(min(2.0, 0.3 + (0.25 * attempt)))
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2.0, 0.3 + (0.25 * attempt)))
    raise ProviderError(f"Provider image call failed after {retries + 1} attempts: {last_error}")
