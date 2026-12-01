from __future__ import annotations
from typing import Any
from .models import Point, Stroke


DEFAULT_STYLE = {
    "stroke_width": 1.5,
    "char_height": 38.0,
    "char_width": 20.0,
    "spacing": 10.0,
    "letter_spacing": 1.0,
    "font_width": 1.0,
    "word_spacing": 0.0,
    "line_gap": 56.0,
    "line_height": 0.8,
    "glyph_style": "gauntly",
    "font_family": "DejaVu Sans",
    "font_size": 60.0,
    "speed": 10.0,
    "text_color": "#000000",
    "paper_bg": "#ffffff",
    "text_color_user_set": 0.0,
    "paper_bg_user_set": 0.0,
    "stroke_width_user_set": 0.0,
    "letter_spacing_user_set": 0.0,
    "font_width_user_set": 0.0,
    "word_spacing_user_set": 0.0,
    "font_size_user_set": 0.0,
    "max_strokes_per_char_user_set": 0.0,
    "max_points_per_stroke_user_set": 0.0,
    "context_cols_user_set": 0.0,
    "context_rows_user_set": 0.0,
    "max_strokes_per_char": 150.0,
    "max_points_per_stroke": 200.0,
    "context_cols": 180.0,
    "context_rows": 210.0,
    "control_points": 4.0,
    "skew_x": 0.0,
    "skew_x_user_set": 0.0,
    "diagram_mode": "no",
    "expression_mode": "no",
    "expression_latex": "",
}

_STRING_KEYS = {
    "font_family",
    "glyph_style",
    "text_color",
    "paper_bg",
    "diagram_mode",
    "expression_mode",
    "expression_latex",
}


def merge_style(overrides: dict[str, Any] | None, base: dict[str, Any] | None = None) -> dict[str, Any]:
    result = dict(base or DEFAULT_STYLE)
    if overrides:
        if overrides.get("font_size") is not None and "font_size_user_set" not in overrides:
            result["font_size_user_set"] = 1.0
        for key, value in overrides.items():
            if key in _STRING_KEYS:
                result[key] = str(value)
            elif key in result:
                try:
                    result[key] = float(value)
                except Exception:
                    result[key] = value
            else:
                result[key] = value
    return result


def strict_bezier_style_from_meta(*, style: dict[str, Any], preset_font_meta: dict[str, Any] | None) -> dict[str, Any]:
    meta = preset_font_meta or {}
    stroke_width = max(0.8, float(meta.get("stroke_width", style.get("stroke_width", 2.2))))
    font_size = max(12, float(meta.get("font_size", style.get("font_size", 60))))
    control_points = round(max(2, min(20, float(meta.get("control_points", style.get("control_points", 4))))))
    return {
        "bezier_enabled": False,
        "bezier_mode": "polyline",
        "bezier_smoothness": 0.92,
        "bezier_step_px": round(max(0.72, min(2.2, 0.7 + 0.22 * stroke_width + 0.003 * font_size)), 4),
        "control_points": control_points,
        "bezier_source": "polyline_faithful",
    }


def raw_canvas_to_strokes(raw: list[list[dict[str, float]]], default_width: float = 2.2) -> list[Stroke]:
    strokes: list[Stroke] = []
    for raw_stroke in raw:
        points = [
            Point(
                x=float(pt.get("x", 0.0)),
                y=float(pt.get("y", 0.0)),
                t=float(pt.get("timestamp", pt.get("t", 0.0))),
                p=float(pt.get("pressure", pt.get("p", 1.0))),
            )
            for pt in raw_stroke
        ]
        if len(points) >= 2:
            strokes.append(Stroke(points=points, width=default_width))
    return strokes
