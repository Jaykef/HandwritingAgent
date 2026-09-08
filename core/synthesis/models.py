from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


_SOURCE_STYLE_SUFFIXES = (
    "generation_attempts",
    "model_svg_text",
    "omit_typography_configs",
    "original_font_size",
    "original_letter_spacing",
    "original_word_spacing",
    "raw_svg_direct_sync",
    "raw_svg_edit_mode",
    "source_svg_text",
    "style_generation_model",
    "style_generation_provider",
    "svg_background_elements",
    "svg_char_elements",
    "svg_defs",
    "svg_exact_geometry",
    "svg_extra_elements",
    "svg_viewbox",
)


def normalize_style(style: Dict[str, Any] | None) -> Dict[str, Any]:
    """Normalize persisted style prefixes without rewriting saved artifacts."""
    normalized = dict(style or {})
    for key, value in list(normalized.items()):
        if key == "source_style" or key.startswith("source_"):
            continue
        if key.endswith("_source_style"):
            normalized.setdefault("source_style", value)
            continue
        for suffix in _SOURCE_STYLE_SUFFIXES:
            if key.endswith(f"_{suffix}"):
                normalized.setdefault(f"source_{suffix}", value)
                break
    if str(normalized.get("synthesis_method", "")).endswith("_style_adaptation_llm"):
        normalized["synthesis_method"] = "source_style_adaptation_llm"
    return normalized


@dataclass
class AgentResult:
    json_path: str
    svg_path: str
    png_path: str
    summary: str
    svg_paper_path: Optional[str] = None
    debug_paper_svg_path: Optional[str] = None
    paper_grid_svg_path: Optional[str] = None
    writing_style_profile_path: Optional[str] = None
    raw_output_path: Optional[str] = None
    raw_svg_path: Optional[str] = None
    debug_svg_path: Optional[str] = None
    debug_rough_svg_path: Optional[str] = None


@dataclass
class Point:
    x: float
    y: float
    t: float = 0.0
    p: float = 1.0


@dataclass
class Stroke:
    points: List[Point]
    width: float = 2.2


@dataclass
class WordInk:
    text: str
    stroke_indices: List[int]
    bbox: Tuple[float, float, float, float]


@dataclass
class InkDocument:
    text: str
    strokes: List[Stroke]
    words: List[WordInk]
    style: Dict[str, Any]
    canvas_width: int
    canvas_height: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "strokes": [
                {
                    "width": stroke.width,
                    "points": [asdict(point) for point in stroke.points],
                }
                for stroke in self.strokes
            ],
            "words": [
                {
                    "text": word.text,
                    "stroke_indices": word.stroke_indices,
                    "bbox": list(word.bbox),
                }
                for word in self.words
            ],
            "style": self.style,
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "InkDocument":
        strokes = []
        for stroke_data in data.get("strokes", []):
            points = [Point(**pt) for pt in stroke_data.get("points", [])]
            strokes.append(Stroke(points=points, width=float(stroke_data.get("width", 2.2))))

        words = []
        for word_data in data.get("words", []):
            bbox = tuple(float(v) for v in word_data.get("bbox", [0.0, 0.0, 0.0, 0.0]))
            words.append(
                WordInk(
                    text=str(word_data.get("text", "")),
                    stroke_indices=[int(i) for i in word_data.get("stroke_indices", [])],
                    bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                )
            )

        numeric_style_keys = {
            "stroke_width",
            "char_height",
            "char_width",
            "font_width",
            "spacing",
            "letter_spacing",
            "word_spacing",
            "line_gap",
            "line_height",
            "control_points",
        }
        parsed_style: Dict[str, Any] = {}
        for k, v in normalize_style(data.get("style", {})).items():
            key = str(k)
            if key in numeric_style_keys:
                try:
                    parsed_style[key] = float(v)
                except (TypeError, ValueError):
                    continue
            else:
                parsed_style[key] = v

        return InkDocument(
            text=str(data.get("text", "")),
            strokes=strokes,
            words=words,
            style=parsed_style,
            canvas_width=int(data.get("canvas_width", 1200)),
            canvas_height=int(data.get("canvas_height", 260)),
        )
