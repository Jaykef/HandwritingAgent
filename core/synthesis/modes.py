from __future__ import annotations

from typing import Any

CONVERSATIONAL = "conversational"
NON_CONVERSATIONAL = "non_conversational"


def mode_value(value: Any) -> str:
    value = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return value if value in {CONVERSATIONAL, NON_CONVERSATIONAL} else ""


def normalize_mode(value: Any) -> str:
    return mode_value(value) or NON_CONVERSATIONAL


def infer_mode(
    explicit: Any = None, *, prompt: Any = None, text: Any = None, source_text: Any = None, target_text: Any = None
) -> str:
    mode = mode_value(explicit)
    if mode == CONVERSATIONAL:
        return mode

    def clean(value: Any) -> str:
        return " ".join(str(value or "").split()).casefold()

    if (clean(prompt) and clean(text) and clean(prompt) != clean(text)) or (
        clean(source_text) and clean(target_text) and clean(source_text) != clean(target_text)
    ):
        return CONVERSATIONAL
    return mode or NON_CONVERSATIONAL


_THINKING = {
    "openai": ("minimal", "low", "medium", "high", "xhigh"),
    "gemini": ("minimal", "low", "medium", "high"),
    "anthropic": ("low", "medium", "high", "xhigh", "max"),
}
_OFF = {"", "0", "false", "no", "none", "off", "skip", "disable", "disabled"}


def thinking_options(provider: Any, model: Any = None) -> tuple[str, ...]:
    provider = str(provider or "").strip().lower()
    model = str(model or "").strip().lower()
    options = _THINKING.get(provider, ())
    if provider == "gemini" and model.startswith("gemini-3") and "pro" in model:
        return tuple(level for level in options if level != "minimal")
    if provider == "anthropic" and model and not model.startswith("claude-opus-4-7"):
        return ()
    return options


def thinking_state(
    provider: Any, level: Any = None, enabled: Any = None, model: Any = None
) -> tuple[str | None, bool | None]:
    options = thinking_options(provider, model)
    if not options:
        return None, None
    value = str(level or "medium").strip().lower()
    if value in _OFF:
        return "none", False
    if value not in options:
        raise ValueError(f"Invalid thinking level {level!r} for {provider}: {', '.join(options)}")
    if enabled is not None and str(enabled).strip().lower() in _OFF:
        return "none", False
    return value, True
