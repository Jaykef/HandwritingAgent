from __future__ import annotations

import atexit
import base64
from io import BytesIO
from importlib import metadata as importlib_metadata
from pathlib import Path
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests
from google import genai
from google.genai import types
from openai import OpenAI
from PIL import Image

default_models: dict[str, str] = {
    "openai": "gpt-5.6-sol",
    "gemini": "gemini-3.5-flash",
    "anthropic": "claude-opus-4-7",
}
supported_providers = frozenset(default_models)
_LOGGER = logging.getLogger(__name__)

GEMINI_SDK_MIN_VERSION = "1.73.1"
_GEMINI_CLIENT_CACHE_LOCK = threading.Lock()
_GEMINI_CLIENT_CACHE: dict[str, Any] = {}

ANTHROPIC_API_URL = (
    os.getenv("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages").strip()
    or "https://api.anthropic.com/v1/messages"
)
ANTHROPIC_API_VERSION = os.getenv("ANTHROPIC_API_VERSION", "2023-06-01").strip() or "2023-06-01"

_ANTHROPIC_EFFORT_ALLOWED = frozenset({"low", "medium", "high", "xhigh", "max"})

# OpenAI Responses API — reasoning models (https://platform.openai.com/docs/guides/reasoning)
_OPENAI_REASONING_ALLOWED = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
_OPENAI_REASONING_SKIP = frozenset({"skip", "false", "off", "no", "disable", "disabled"})
_OPENAI_TEXT_VERBOSITY_ALLOWED = frozenset({"low", "medium", "high"})


def _openai_reasoning(thinking_level: str | None = None, thinking_enabled: bool | None = None) -> dict[str, Any] | None:
    """
    Build the `reasoning` object for `client.responses.create`.
    Effort levels: none, minimal, low, medium, high, xhigh (model-dependent).
    Set OPENAI_REASONING_EFFORT=skip (or false/off) to omit `reasoning` entirely.
    Optional OPENAI_REASONING_SUMMARY=auto|detailed|concise for reasoning summaries (org verification may apply).
    """
    raw = str(thinking_level or os.getenv("OPENAI_REASONING_EFFORT", "") or "medium").strip().lower()
    if thinking_enabled is False:
        raw = "none"
    if not raw or raw in _OPENAI_REASONING_SKIP:
        return None
    if raw not in _OPENAI_REASONING_ALLOWED:
        raise ProviderError(
            f"Invalid OPENAI_REASONING_EFFORT={raw!r}. "
            f"Use one of: {', '.join(sorted(_OPENAI_REASONING_ALLOWED))} "
            f"or one of: {', '.join(sorted(_OPENAI_REASONING_SKIP))} to disable."
        )
    out: dict[str, Any] = {"effort": raw}
    summary = os.getenv("OPENAI_REASONING_SUMMARY", "").strip().lower()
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
    text = _clean_text(getattr(response, "output_text", None) or "")
    if not text:
        chunks = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                piece = getattr(content, "text", None)
                if piece:
                    chunks.append(str(piece))
        text = _clean_text("\n".join(chunks))
    return text


def _openai_has_temperature(model: str | None) -> bool:
    """
    GPT-5 reasoning models may reject sampling params like `temperature`.
    Keep this conservative and omit `temperature` for gpt-5* ids.
    """
    m = str(model or "").strip().lower()
    if not m:
        return True
    if m.startswith("gpt-5"):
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


def _version_key(version: str) -> tuple[int, ...]:
    parts = [int(piece) for piece in re.findall(r"\d+", str(version or ""))]
    return tuple(parts or [0])


def _close_gemini_client(client: Any) -> None:
    if client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _close_all_gemini_clients() -> None:
    with _GEMINI_CLIENT_CACHE_LOCK:
        clients = list(_GEMINI_CLIENT_CACHE.values())
        _GEMINI_CLIENT_CACHE.clear()
    for client in clients:
        _close_gemini_client(client)


atexit.register(_close_all_gemini_clients)


def _load_gemini_sdk() -> tuple[Any, Any]:
    try:
        version = str(importlib_metadata.version("google-genai") or "").strip()
    except Exception:
        version = ""
    if version and _version_key(version) < _version_key(GEMINI_SDK_MIN_VERSION):
        raise ProviderError(
            f"google-genai>={GEMINI_SDK_MIN_VERSION} required; found {version}. "
            f"Run: pip install -U 'google-genai>={GEMINI_SDK_MIN_VERSION}'"
        )
    return genai, types


def _gemini_model_name(model: str | None) -> str:
    raw = str(model or "").strip().lower()
    alias_map = {
        "gemini-3.1-pro-preview": "gemini-3-pro-preview",
        "gemini-3.1-pro-image-preview": "gemini-3-pro-image-preview",
        "gemini-3.1-flash-preview": "gemini-3-flash-preview",
        "gemini-2.5-flash-image-preview": "gemini-2.5-flash-image",
    }
    return alias_map.get(raw, raw)


def models() -> dict[str, str]:
    gemini_base = _gemini_model_name(
        os.getenv("GEMINI_MODEL", default_models["gemini"]).strip() or default_models["gemini"]
    )
    gemini_generated_image = _gemini_model_name(
        os.getenv("GEMINI_GENERATED_IMAGE_MODEL", "").strip()
        or os.getenv("GEMINI_FIGURE_IMAGE_MODEL", "").strip()
        or "gemini-3.1-flash-image-preview"
    )
    gemini_text_default = _gemini_model_name(os.getenv("GEMINI_TEXT_MODEL", "").strip() or "gemini-3.5-flash")
    return {
        "openai": os.getenv("OPENAI_MODEL", default_models["openai"]).strip() or default_models["openai"],
        "anthropic": os.getenv("ANTHROPIC_MODEL", default_models["anthropic"]).strip() or default_models["anthropic"],
        "gemini": gemini_base,
        "gemini_text": gemini_text_default,
        "gemini_image": _gemini_model_name(os.getenv("GEMINI_IMAGE_MODEL", gemini_base).strip() or gemini_base),
        "gemini_generated_image": gemini_generated_image,
    }


def available(provider: str) -> bool:
    p = (provider or "").strip().lower()
    if p == "openai":
        return bool(os.getenv("OPENAI_API_KEY", "").strip())
    if p == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    if p == "gemini":
        return bool(os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip())
    return False


def get_default_provider() -> str:
    return "openai"


def _anthropic_model_name(model: str | None) -> str:
    raw = str(model or "").strip().lower()
    # Accept common alias/typo variants and normalize to a supported model id.
    alias_map = {
        "claude-sonnet-4-7": "claude-opus-4-7",
    }
    return alias_map.get(raw, raw)


def _is_anthropic_opus_47(model: str | None) -> bool:
    return _anthropic_model_name(model).startswith("claude-opus-4-7")


def _anthropic_overrides(
    model: str | None, thinking_level: str | None = None, thinking_enabled: bool | None = None
) -> dict[str, Any]:
    if not _is_anthropic_opus_47(model):
        return {}
    if thinking_enabled is False:
        return {"thinking": {"type": "disabled"}}
    level = str(thinking_level or "medium").strip().lower()
    if level not in _ANTHROPIC_EFFORT_ALLOWED:
        raise ProviderError(
            f"Invalid Anthropic effort {level!r}. Use one of: {', '.join(sorted(_ANTHROPIC_EFFORT_ALLOWED))}."
        )
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": level}}


def _anthropic_json_prefill(response_mime_type: str | None, response_json_schema: Any) -> str:
    mime = str(response_mime_type or "").strip().lower()
    if mime != "application/json":
        return ""
    schema = response_json_schema if isinstance(response_json_schema, dict) else {}
    root_type = str(schema.get("type", "") or "").strip().lower()
    return "[" if root_type == "array" else "{"


def _anthropic_apply_prefill(text: str, prefix: str) -> str:
    cleaned = _clean_text(text)
    if not prefix:
        return cleaned
    stripped = cleaned.lstrip()
    if stripped.startswith(prefix):
        return stripped
    return f"{prefix}{stripped}"


def _anthropic_image_limits(model: str | None) -> tuple[int, int]:
    if _is_anthropic_opus_47(model):
        return 2576, 3_750_000
    return 1568, 1_150_000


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


def _anthropic_image(image: Any, model: str | None) -> tuple[str, str]:
    data_url = _image_to_data_url(image)
    max_longest, max_pixels = _anthropic_image_limits(model)
    data_url = _resize_image(
        data_url,
        max_longest=max_longest,
        max_pixels=max_pixels,
    )
    prefix, _, payload = data_url.partition(",")
    if not prefix.startswith("data:image/") or not payload:
        raise ProviderError("Image payload must be a valid data URL.")
    mime = prefix[5:].split(";", 1)[0].strip() or "image/png"
    return mime, payload.strip()


def _anthropic_text(message: Any) -> tuple[str, str]:
    text_parts = []
    thinking_parts = []
    content = []
    if isinstance(message, dict):
        content = list(message.get("content") or [])
    else:
        content = list(getattr(message, "content", []) or [])
    for block in content:
        if isinstance(block, dict):
            block_type = str(block.get("type", "") or "").strip().lower()
            if block_type == "text":
                text_parts.append(str(block.get("text", "") or ""))
                continue
            if block_type in {"thinking", "redacted_thinking"}:
                thinking_text = block.get("thinking")
                if thinking_text is None:
                    thinking_text = block.get("text")
                if thinking_text:
                    thinking_parts.append(str(thinking_text))
            continue
        block_type = str(getattr(block, "type", "") or "").strip().lower()
        if block_type == "text":
            text_parts.append(str(getattr(block, "text", "") or ""))
            continue
        if block_type in {"thinking", "redacted_thinking"}:
            thinking_text = getattr(block, "thinking", None)
            if thinking_text is None:
                thinking_text = getattr(block, "text", None)
            if thinking_text:
                thinking_parts.append(str(thinking_text))
    return _clean_text("\n".join([p for p in text_parts if p])), _clean_text(
        "\n".join([p for p in thinking_parts if p])
    )


def _anthropic_headers(*, betas: list[str] | None = None) -> dict[str, str]:
    headers = {
        "x-api-key": _require_key("ANTHROPIC_API_KEY"),
        "anthropic-version": ANTHROPIC_API_VERSION,
        "content-type": "application/json",
    }
    beta_values = [str(beta or "").strip() for beta in list(betas or []) if str(beta or "").strip()]
    if beta_values:
        headers["anthropic-beta"] = ",".join(beta_values)
    return headers


def _anthropic_max_tokens(max_tokens: int | None, *, model: str | None, image: bool = False) -> int:
    if max_tokens is not None:
        return max(1, int(max_tokens))
    if _is_anthropic_opus_47(model):
        return 16000 if image else 4096
    return 4096 if image else 1024


def _anthropic_post_messages(
    payload: dict[str, Any], *, timeout: float, betas: list[str] | None = None
) -> dict[str, Any]:
    response = requests.post(
        ANTHROPIC_API_URL,
        headers=_anthropic_headers(betas=betas),
        json=payload,
        timeout=timeout,
    )
    try:
        data = response.json()
    except Exception:
        data = None
    if response.status_code >= 400:
        detail = ""
        err_type = ""
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                err_type = str(err.get("type", "") or "").strip()
                detail = str(err.get("message", "") or "").strip()
            elif err:
                detail = str(err).strip()
            if not detail:
                detail = str(data.get("message", "") or "").strip()
        if not detail:
            detail = response.text.strip()
        suffix = f" [{err_type}]" if err_type else ""
        raise ProviderError(f"Anthropic API error ({response.status_code}){suffix}: {detail or 'unknown error'}")
    if not isinstance(data, dict):
        raise ProviderError("Anthropic response was not valid JSON.")
    return data


@dataclass
class ProviderResponse:
    provider: str
    model: str
    text: str
    thinking: str = ""
    reasoning_tokens: int | None = None
    raw_response: dict[str, Any] | None = None


@dataclass
class GeneratedImage:
    data: bytes
    mime_type: str = "image/png"


@dataclass
class ProviderImageResponse:
    provider: str
    model: str
    images: list[GeneratedImage]
    text: str = ""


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
    text = str(getattr(response, "text", "") or "")
    if text:
        match = re.search(r"<thinking\b[^>]*>([\s\S]*?)</thinking>", text, flags=re.IGNORECASE)
        if match:
            content = str(match.group(1) or "").strip()
            if content:
                fragments.append(content)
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


def _extract_gemini_output(response: Any) -> tuple[str, str]:
    direct_text = _clean_text(getattr(response, "text", None) or "")
    visible_parts: list[str] = []
    thinking_parts: list[str] = []
    for candidate in list(getattr(response, "candidates", []) or []):
        content = getattr(candidate, "content", None)
        cand_parts = list(getattr(content, "parts", []) or []) if content is not None else []
        for part in cand_parts:
            piece = getattr(part, "text", None)
            thought = bool(getattr(part, "thought", False))
            if piece is None and isinstance(part, dict):
                piece = part.get("text")
                thought = bool(part.get("thought", False))
            if piece:
                if thought:
                    thinking_parts.append(str(piece))
                else:
                    visible_parts.append(str(piece))
    visible_text = _clean_text("".join(visible_parts))
    thinking_text = _clean_text("\n".join(thinking_parts))
    if visible_text and "<svg" in visible_text.lower():
        return visible_text, thinking_text
    if direct_text and "<svg" in direct_text.lower():
        return direct_text, thinking_text
    if visible_text and len(visible_text) >= len(direct_text):
        return visible_text, thinking_text
    return direct_text or visible_text, thinking_text


def _gemini_response(
    *,
    response: Any,
    use_model: str,
    image_mode: bool,
) -> ProviderResponse:
    text, thinking = _extract_gemini_output(response)
    if not text:
        if image_mode:
            raise ProviderError("Gemini image response did not contain text output.")
        raise ProviderError("Gemini response did not contain text output.")
    return ProviderResponse(provider="gemini", model=use_model, text=text, thinking=thinking)


def _gemini_response_parts(response: Any) -> list[Any]:
    parts = list(getattr(response, "parts", []) or [])
    if parts:
        return parts
    out: list[Any] = []
    for candidate in list(getattr(response, "candidates", []) or []):
        content = getattr(candidate, "content", None)
        out.extend(list(getattr(content, "parts", []) or []))
    return out


def _gemini_images(response: Any) -> tuple[list[GeneratedImage], str]:
    images: list[GeneratedImage] = []
    text_parts: list[str] = []
    for part in _gemini_response_parts(response):
        piece = getattr(part, "text", None)
        if piece is None and isinstance(part, dict):
            piece = part.get("text")
        if piece:
            text_parts.append(str(piece))
        inline = getattr(part, "inline_data", None)
        if inline is None and isinstance(part, dict):
            inline = part.get("inline_data") or part.get("inlineData")
        if inline is None:
            continue
        mime = (
            str(
                getattr(inline, "mime_type", None)
                or getattr(inline, "mimeType", None)
                or (inline.get("mime_type") if isinstance(inline, dict) else "")
                or (inline.get("mimeType") if isinstance(inline, dict) else "")
                or "image/png"
            ).strip()
            or "image/png"
        )
        data = getattr(inline, "data", None)
        if data is None and isinstance(inline, dict):
            data = inline.get("data")
        raw: bytes | None = None
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
        elif isinstance(data, str) and data.strip():
            try:
                raw = base64.b64decode(data)
            except Exception:
                raw = None
        if raw is None:
            as_image = getattr(part, "as_image", None)
            if callable(as_image):
                try:
                    pil_image = as_image()
                    buf = BytesIO()
                    fmt = "PNG" if mime.endswith("png") else "JPEG"
                    pil_image.save(buf, format=fmt)
                    raw = buf.getvalue()
                except Exception:
                    raw = None
        if raw:
            images.append(GeneratedImage(data=raw, mime_type=mime))
    return images, _clean_text("\n".join(text_parts))


def _gemini_model_token(model: str | None) -> str:
    return str(model or "").strip().lower()


def _gemini_is_flash_model(model: str | None) -> bool:
    token = _gemini_model_token(model)
    return "flash" in token and "pro" not in token


def _gemini_is_pro_model(model: str | None) -> bool:
    return "pro" in _gemini_model_token(model)


def _gemini_default_thinking(model: str | None, *, image_mode: bool) -> str:
    override_keys = (
        ("GEMINI_IMAGE_THINKING_LEVEL", "GEMINI_THINKING_LEVEL")
        if image_mode
        else ("GEMINI_TEXT_THINKING_LEVEL", "GEMINI_THINKING_LEVEL")
    )
    for key in override_keys:
        value = str(os.getenv(key, "") or "").strip().lower()
        if value:
            return value
    return "medium"


def _gemini_temperature_value(model: str | None, temperature: float | None) -> float | None:
    override = str(os.getenv("GEMINI_TEMPERATURE", "") or "").strip()
    if override:
        try:
            return float(override)
        except Exception as exc:
            raise ProviderError(f"Invalid GEMINI_TEMPERATURE={override!r}") from exc
    try:
        value = float(temperature if temperature is not None else 0.2)
    except Exception:
        return None
    keep_explicit = str(os.getenv("GEMINI_KEEP_TEMPERATURE", "") or "").strip().lower() in {"1", "true", "yes", "on"}
    if _gemini_model_token(model).startswith("gemini-3") and not keep_explicit and abs(value - 0.2) < 1e-9:
        return None
    return value


def _gemini_thinking(
    model: str | None,
    thinking_level: str | None,
    *,
    image_mode: bool,
) -> str | None:
    token = _gemini_model_token(model)
    level = str(thinking_level or "").strip().lower() or _gemini_default_thinking(token, image_mode=image_mode)
    if not level:
        return None
    if level == "max":
        level = "high"
    if level in {"off", "none", "disable", "disabled"}:
        level = "minimal" if _gemini_is_flash_model(token) else "low"
    if level not in {"minimal", "low", "medium", "high"}:
        raise ProviderError(f"Invalid Gemini thinking level {level!r}. Use minimal, low, medium, or high.")
    if token.startswith("gemini-3") and _gemini_is_pro_model(token) and level == "minimal":
        raise ProviderError(f"{model} does not support minimal thinking; use low, medium, or high.")
    return level


def _gemini_thinking_config(
    types_module: Any,
    thinking_level: str | None,
    *,
    model: str | None,
    image_mode: bool,
    thinking_enabled: bool | None = None,
) -> Any:
    if thinking_enabled is False:
        return None
    level = _gemini_thinking(model, thinking_level, image_mode=image_mode)
    if not level:
        return None
    fields = set(getattr(getattr(types_module, "ThinkingConfig", None), "model_fields", {}).keys())
    if "thinking_level" in fields:
        return types_module.ThinkingConfig(thinking_level=level)
    config_kwargs: dict[str, Any] = {}
    if "include_thoughts" in fields:
        config_kwargs["include_thoughts"] = True
    if "thinking_budget" in fields:
        budget_map = {
            "off": 0,
            "none": 0,
            "minimal": 0,
            "low": 1024,
            "medium": 4096,
            "high": 8192,
            "max": 24576,
        }
        config_kwargs["thinking_budget"] = int(budget_map.get(level, 1024))
    if not config_kwargs:
        return None
    return types_module.ThinkingConfig(**config_kwargs)


def _gemini_api_key_candidates() -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(env_name, "").strip()
        if not value or value in seen:
            continue
        candidates.append((env_name, value))
        seen.add(value)
    return candidates


def _gemini_invalid_key_error(exc: Exception) -> bool:
    message = str(exc or "").strip().lower()
    markers = (
        "api_key_invalid",
        "api key invalid",
        "api key expired",
        "please renew the api key",
        "expired",
    )
    return any(marker in message for marker in markers)


def _gemini_transient_error(exc: Exception) -> bool:
    message = str(exc or "").strip().lower()
    class_name = exc.__class__.__name__.strip().lower()
    class_markers = (
        "remoteprotocolerror",
        "transporterror",
        "protocolerror",
        "connecterror",
        "readerror",
        "connecttimeout",
        "readtimeout",
        "writetimeout",
        "timeout",
    )
    if any(marker in class_name for marker in class_markers):
        return True
    message_markers = (
        "server disconnected without sending a response",
        "connection reset by peer",
        "connection aborted",
        "connection refused",
        "temporary failure",
        "temporarily unavailable",
        "service unavailable",
        "gateway timeout",
        "timed out",
        "timeout",
        "remote protocol error",
        "http2",
    )
    return any(marker in message for marker in message_markers)


def _gemini_retries() -> int:
    raw = str(os.getenv("GEMINI_TRANSPORT_RETRIES", "2") or "2").strip()
    try:
        return max(0, min(8, int(raw)))
    except Exception:
        return 2


def _gemini_retry_delay(attempt: int) -> float:
    return min(8.0, 0.75 * (2 ** max(0, int(attempt))))


def _gemini_key_debug_hint(source: str) -> str:
    return (
        f"Gemini is currently reading the key from {source}. "
        "If you updated the key in a notebook via `!export`, that does not change the Python process environment; "
        "use `os.environ[...] = ...`, `%env ...`, or restart the kernel/session."
    )


def _get_cached_gemini_client(genai_module: Any, api_key: str) -> Any:
    key = str(api_key or "")
    with _GEMINI_CLIENT_CACHE_LOCK:
        client = _GEMINI_CLIENT_CACHE.get(key)
        if client is None:
            client = genai_module.Client(api_key=api_key)
            _GEMINI_CLIENT_CACHE[key] = client
        return client


def _gemini_call_with_fallback(make_call: Any) -> Any:
    candidates = _gemini_api_key_candidates()
    if not candidates:
        raise ProviderError("Missing API key: GEMINI_API_KEY or GOOGLE_API_KEY")

    last_error: Exception | None = None
    last_source = candidates[0][0]
    invalid_key_seen = False
    transport_retries = _gemini_retries()
    for i, (source, api_key) in enumerate(candidates):
        last_source = source
        for attempt in range(transport_retries + 1):
            try:
                genai, _types = _load_gemini_sdk()
                client = _get_cached_gemini_client(genai, api_key)
                return make_call(client, source)
            except Exception as exc:
                last_error = exc
                if _gemini_invalid_key_error(exc):
                    invalid_key_seen = True
                    if i < len(candidates) - 1:
                        break
                    break
                if _gemini_transient_error(exc) and attempt < transport_retries:
                    time.sleep(_gemini_retry_delay(attempt))
                    continue
                break
        else:
            continue
        if _gemini_invalid_key_error(last_error or Exception()) and i < len(candidates) - 1:
            continue
        if last_error is not None and _gemini_transient_error(last_error) and i < len(candidates) - 1:
            continue
        break

    if last_error is None:
        raise ProviderError("Gemini provider failed before making a request.")
    if invalid_key_seen or _gemini_invalid_key_error(last_error):
        hint = _gemini_key_debug_hint(last_source)
        raise ProviderError(f"{last_error} {hint}")
    raise ProviderError(str(last_error))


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
    reasoning = _openai_reasoning(thinking_level, thinking_enabled)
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
            return ProviderResponse(provider="openai", model=use_model, text=text)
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


def _attachment_items(attachments: Any) -> list[Any]:
    if attachments is None:
        return []
    if isinstance(attachments, (list, tuple)):
        return list(attachments)
    return [attachments]


def _image_base64_and_mime(image: Any) -> tuple[str, str]:
    data_url = _image_to_data_url(image)
    prefix, _, payload = data_url.partition(",")
    if not prefix.startswith("data:image/") or not payload:
        raise ProviderError("Image payload must be a valid data URL.")
    mime = prefix[5:].split(";", 1)[0].strip() or "image/png"
    return mime, payload.strip()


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
    reasoning = _openai_reasoning(thinking_level, thinking_enabled)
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
            return ProviderResponse(provider="openai", model=use_model, text=text)
        break

    _openai_raise_if_incomplete(last_response, last_text)
    raise ProviderError("OpenAI image response did not contain text output.")


def _anthropic_complete_image(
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
    use_model = _anthropic_model_name(model or models()["anthropic"])
    content = []
    for item in _image_items(image):
        mime, b64 = _anthropic_image(item, use_model)
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}})
    content.append({"type": "text", "text": prompt})
    json_prefill = _anthropic_json_prefill(response_mime_type, response_json_schema)
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": content,
        }
    ]
    if json_prefill:
        messages.append({"role": "assistant", "content": json_prefill})
    payload: dict[str, Any] = {
        "model": use_model,
        "max_tokens": _anthropic_max_tokens(max_tokens, model=use_model, image=True),
        "messages": messages,
    }
    if not _is_anthropic_opus_47(use_model):
        payload["temperature"] = float(temperature)
    payload.update(_anthropic_overrides(use_model, thinking_level, thinking_enabled))
    if system:
        payload["system"] = system

    message = _anthropic_post_messages(payload, timeout=180.0)
    text, thinking = _anthropic_text(message)
    text = _anthropic_apply_prefill(text, json_prefill)
    if not text:
        raise ProviderError("Anthropic image response did not contain text output.")
    return ProviderResponse(
        provider="anthropic", model=str(message.get("model") or use_model), text=text, thinking=thinking
    )


def _gemini_complete_image(
    prompt: str,
    system: str | None,
    model: str | None,
    image: Any,
    attachments: Any,
    max_tokens: int | None,
    temperature: float,
    response_mime_type: str | None = None,
    response_json_schema: Any = None,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> ProviderResponse:
    _genai, types = _load_gemini_sdk()
    defaults = models()
    use_model = _gemini_model_name(model or defaults.get("gemini_image") or defaults["gemini"])
    temperature_value = _gemini_temperature_value(use_model, temperature)
    config_kwargs: dict[str, Any] = {"system_instruction": system or None}
    if temperature_value is not None:
        config_kwargs["temperature"] = temperature_value
    if max_tokens is not None:
        config_kwargs["max_output_tokens"] = int(max_tokens)
    thinking_config = _gemini_thinking_config(
        types,
        thinking_level,
        model=use_model,
        image_mode=True,
        thinking_enabled=thinking_enabled,
    )
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config
    if response_mime_type:
        config_kwargs["response_mime_type"] = str(response_mime_type)
    if response_json_schema is not None:
        config_kwargs["response_json_schema"] = response_json_schema
    config = types.GenerateContentConfig(**config_kwargs)

    def _call(client: Any, _source: str) -> ProviderResponse:
        parts = [types.Part.from_text(text=prompt)]
        uploaded_names: list[str] = []
        try:
            for attachment in _attachment_items(attachments):
                if not isinstance(attachment, dict):
                    continue
                path_raw = str(attachment.get("path", "") or "").strip()
                if not path_raw:
                    continue
                path = Path(path_raw).expanduser().resolve()
                if not path.is_file():
                    raise ProviderError(f"Gemini attachment file not found: {path}")
                mime_type = str(attachment.get("mime_type", "") or "").strip() or None
                display_name = str(attachment.get("display_name", "") or path.name).strip() or path.name
                upload_config = types.UploadFileConfig(
                    mimeType=mime_type,
                    displayName=display_name,
                )
                uploaded = client.files.upload(file=str(path), config=upload_config)
                upload_name = str(getattr(uploaded, "name", "") or "").strip()
                upload_uri = str(getattr(uploaded, "uri", "") or getattr(uploaded, "file_uri", "") or "").strip()
                upload_mime = str(
                    getattr(uploaded, "mime_type", "") or getattr(uploaded, "mimeType", "") or mime_type or ""
                ).strip()
                if upload_name:
                    uploaded_names.append(upload_name)
                if not upload_uri:
                    raise ProviderError("Gemini file upload did not return a file URI.")
                parts.append(types.Part.from_uri(file_uri=upload_uri, mime_type=upload_mime or mime_type))

            for item in _image_items(image):
                mime, b64 = _image_base64_and_mime(item)
                parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))

            response = client.models.generate_content(
                model=use_model,
                contents=[types.Content(role="user", parts=parts)],
                config=config,
            )
            return _gemini_response(
                response=response,
                use_model=use_model,
                image_mode=True,
            )
        finally:
            for upload_name in uploaded_names:
                try:
                    client.files.delete(name=upload_name)
                except Exception:
                    pass

    return _gemini_call_with_fallback(_call)


def _gemini_generate_image(
    prompt: str,
    system: str | None,
    model: str | None,
    image: Any = None,
    temperature: float = 0.4,
) -> ProviderImageResponse:
    _genai, types = _load_gemini_sdk()
    defaults = models()
    use_model = _gemini_model_name(model or defaults.get("gemini_generated_image") or "gemini-3.1-flash-image-preview")
    temperature_value = _gemini_temperature_value(use_model, temperature)
    config_kwargs: dict[str, Any] = {"system_instruction": system or None}
    if temperature_value is not None:
        config_kwargs["temperature"] = temperature_value
    config = types.GenerateContentConfig(**config_kwargs)

    def _call(client: Any, _source: str) -> ProviderImageResponse:
        parts = [types.Part.from_text(text=prompt)]
        for item in _image_items(image):
            mime, b64 = _image_base64_and_mime(item)
            parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        response = client.models.generate_content(
            model=use_model,
            contents=[types.Content(role="user", parts=parts)],
            config=config,
        )
        images, text = _gemini_images(response)
        if not images:
            raise ProviderError("Gemini image generation did not return image output.")
        return ProviderImageResponse(provider="gemini", model=use_model, images=images, text=text)

    return _gemini_call_with_fallback(_call)


def _anthropic_complete(
    prompt: str,
    system: str | None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> ProviderResponse:
    use_model = _anthropic_model_name(model or models()["anthropic"])

    payload: dict[str, Any] = {
        "model": use_model,
        "max_tokens": _anthropic_max_tokens(max_tokens, model=use_model, image=False),
        "messages": [{"role": "user", "content": prompt}],
    }
    if not _is_anthropic_opus_47(use_model):
        payload["temperature"] = float(temperature)
    payload.update(_anthropic_overrides(use_model, thinking_level, thinking_enabled))
    if system:
        payload["system"] = system

    message = _anthropic_post_messages(payload, timeout=180.0)
    text, thinking = _anthropic_text(message)

    if not text:
        raise ProviderError("Anthropic response did not contain text output.")

    return ProviderResponse(
        provider="anthropic", model=str(message.get("model") or use_model), text=text, thinking=thinking
    )


def _gemini_complete(
    prompt: str,
    system: str | None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> ProviderResponse:
    _genai, types = _load_gemini_sdk()
    defaults = models()
    use_model = _gemini_model_name(model or defaults.get("gemini_text") or defaults["gemini"])
    temperature_value = _gemini_temperature_value(use_model, temperature)

    config_kwargs: dict[str, Any] = {
        "max_output_tokens": int(max_tokens),
        "system_instruction": system or None,
    }
    thinking_config = _gemini_thinking_config(
        types,
        thinking_level,
        model=use_model,
        image_mode=False,
        thinking_enabled=thinking_enabled,
    )
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config
    if temperature_value is not None:
        config_kwargs["temperature"] = temperature_value
    config = types.GenerateContentConfig(**config_kwargs)
    return _gemini_call_with_fallback(
        lambda client, _source: _gemini_response(
            response=client.models.generate_content(
                model=use_model,
                contents=prompt,
                config=config,
            ),
            use_model=use_model,
            image_mode=False,
        )
    )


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
            if provider_norm == "openai":
                response = _openai_complete(prompt, system, model, max_tokens, temp, thinking_level, thinking_enabled)
            elif provider_norm == "anthropic":
                response = _anthropic_complete(
                    prompt, system, model, max_tokens, temp, thinking_level, thinking_enabled
                )
            else:
                response = _gemini_complete(
                    prompt,
                    system,
                    model,
                    max_tokens,
                    temp,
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
            if provider_norm == "openai":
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
            elif provider_norm == "anthropic":
                response = _anthropic_complete_image(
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
            else:
                response = _gemini_complete_image(
                    prompt,
                    system,
                    model,
                    image,
                    attachments,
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


def generate_image(
    provider: str,
    prompt: str,
    image: Any = None,
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.4,
    retries: int = 1,
) -> ProviderImageResponse:
    provider_norm = (provider or "").strip().lower()
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            temp = max(0.0, float(temperature) - (0.05 * attempt))
            if provider_norm == "gemini":
                return _gemini_generate_image(
                    prompt=prompt,
                    system=system,
                    model=model,
                    image=image,
                    temperature=temp,
                )
            raise ProviderError("Image generation is currently supported only for the gemini provider.")
        except ProviderError as exc:
            last_error = exc
            if "Missing API key" in str(exc) or "supported only" in str(exc):
                raise
            if attempt < retries:
                time.sleep(min(2.5, 0.4 + (0.35 * attempt)))
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2.5, 0.4 + (0.35 * attempt)))
    raise ProviderError(f"Provider generated-image call failed after {retries + 1} attempts: {last_error}")
