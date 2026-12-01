"""Build the traced, segmented handwriting context used to ground synthesis."""

from __future__ import annotations

import base64
import html
import io
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .segmentor import segment_and_classify_image

svg_tracer_version = "local-paper-v5"


def _read_image(value: Any) -> Image.Image:
    if isinstance(value, str):
        raw = value.strip()
        return (
            Image.open(io.BytesIO(base64.b64decode(raw.partition(",")[2])))
            if raw.startswith("data:image/")
            else Image.open(Path(raw).expanduser())
        )
    if not isinstance(value, dict):
        raise ValueError("`input_image` must be a path, data URL, or object.")
    raw = str(value.get("data_url") or "")
    encoded = raw.partition(",")[2] if raw.startswith("data:image/") else str(value.get("base64") or "")
    if encoded:
        return Image.open(io.BytesIO(base64.b64decode(encoded)))
    if value.get("path"):
        return Image.open(Path(str(value["path"])).expanduser())
    raise ValueError("`input_image` must include `data_url`, `base64`, or `path`.")


def _hex(rgb: Any, default: str = "#000000") -> str:
    values = np.asarray(rgb).reshape(-1)
    return (
        default
        if values.size < 3
        else "#" + "".join(f"{int(max(0, min(255, round(float(value))))):02x}" for value in values[:3])
    )


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    mask = cv2.medianBlur(mask.astype(np.uint8) * 255, 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count <= 1:
        return mask
    height, width = mask.shape[:2]
    cleaned = np.zeros_like(mask)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        box_width, box_height = int(stats[index, cv2.CC_STAT_WIDTH]), int(stats[index, cv2.CC_STAT_HEIGHT])
        if area >= max(2, round(mask.size * 0.00008)) and not (box_width > width * 0.96 and box_height > height * 0.42):
            cleaned[labels == index] = 255
    return cleaned


def _pressure(gray: np.ndarray) -> np.ndarray:
    size = min(61, max(15, int(round(min(gray.shape) * 0.22)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return np.maximum(paper.astype(np.int16) - gray.astype(np.int16), 0).astype(np.uint8)


def _ink_mask(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pressure = _pressure(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY))
    active = pressure[pressure > 0]
    threshold = max(9.0, min(45.0, float(np.percentile(active, 88)) * 0.24)) if active.size else 12.0
    return pressure, _clean_mask(pressure > threshold) > 0


def _stroke_width(mask: np.ndarray) -> float | None:
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    peaks = (distance > 0.7) & (distance >= cv2.dilate(distance, np.ones((3, 3), np.float32)))
    radii = distance[peaks]
    return float(np.median(radii) * 2) if radii.size else None


def _skew(mask: np.ndarray) -> float | None:
    edges = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150)
    minimum = max(3, round(min(mask.shape) * 0.05))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(4, minimum), minLineLength=minimum, maxLineGap=2)
    slopes = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4) if lines is not None else []:
        dx, dy = x1 - x0, y1 - y0
        if abs(dy) >= max(3, abs(dx) * 1.05):
            slopes.append(dx / dy)
    if len(slopes) < 3:
        return None
    return float(np.degrees(np.arctan(np.median(slopes))))


def _trace_data(path: Path) -> tuple[np.ndarray, list[tuple[np.ndarray, str]], str, str]:
    pixels = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), dtype=np.uint8)
    paper = np.median(np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])), axis=0)
    pressure, mask = _ink_mask(pixels)
    if not mask.any():
        return pixels, [], _hex(paper), "#000000"
    core = mask & (pressure >= np.quantile(pressure[mask], 0.72))
    ink = np.percentile(pixels[core if core.any() else mask], 12, axis=0)
    bands = []
    for level, pull in ((0.0, 0.70), (0.58, 0.86), (0.84, 1.0)):
        band = mask & (pressure >= np.quantile(pressure[mask], level))
        if band.any():
            color = np.percentile(pixels[band], 20, axis=0) * (1 - pull) + ink * pull
            bands.append((_clean_mask(band), _hex(color)))
    return pixels, bands, _hex(paper), _hex(ink)


def _path(mask: np.ndarray) -> str:
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        points = contour.reshape(-1, 2)
        if len(points) > 1:
            parts.append(f"M{points[0, 0]} {points[0, 1]} " + " ".join(f"L{x} {y}" for x, y in points[1:]) + " Z")
    return " ".join(parts)


def trace_png_to_svg(image_path: str | Path, output_svg: str | Path | None = None) -> tuple[str, dict[str, Any]]:
    pixels, bands, paper, ink = _trace_data(Path(image_path))
    height, width = pixels.shape[:2]
    paths = "".join(f'<path d="{_path(mask)}" fill="{color}" fill-rule="evenodd"/>' for mask, color in bands)
    svg = (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect class="paper-fill" x="0" y="0" width="{width}" height="{height}" fill="{paper}"/>'
        f'<g class="handwriting" data-ink-color="{ink}" data-pressure="layered" '
        f'data-tracer-version="{svg_tracer_version}">{paths}</g></svg>'
    )
    if output_svg is not None:
        Path(output_svg).write_text(svg, encoding="utf-8")
    return svg, {"width": width, "height": height, "background_color": paper, "ink_color": ink}


def image_metrics(value: Any) -> dict[str, Any]:
    pixels = np.asarray(ImageOps.exif_transpose(_read_image(value)).convert("RGB"), dtype=np.uint8)
    height, width = pixels.shape[:2]
    paper = np.median(np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])), axis=0)
    _, mask = _ink_mask(pixels)
    result = {"width": width, "height": height, "paper_bg": _hex(paper)}
    if mask.any():
        ys, xs = np.nonzero(mask)
        # Separate rows of handwriting before estimating the reference letter height.
        edges = np.flatnonzero(np.diff(mask.any(axis=1).astype(int), prepend=0, append=0))
        band_heights = edges[1::2] - edges[::2]
        result.update(
            ink_bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            ink_width=float(np.ptp(xs) + 1),
            ink_height=float(np.ptp(ys) + 1),
            font_size=float(np.median(band_heights[band_heights >= 0.25 * max(band_heights)])),
            text_color=_hex(np.percentile(pixels[mask], 5, axis=0)),
        )
        stroke_width, skew_x = _stroke_width(mask), _skew(mask)
        if stroke_width is not None:
            result["stroke_width"] = stroke_width
        if skew_x is not None:
            result["skew_x"] = skew_x
    return result


def _source_path(value: Any) -> tuple[Path, Path | None]:
    if isinstance(value, dict) and value.get("path"):
        return Path(str(value["path"])).expanduser(), None
    if isinstance(value, str) and not value.strip().startswith("data:image/"):
        return Path(value).expanduser(), None
    handle = tempfile.NamedTemporaryFile(prefix="sample-", suffix=".png", delete=False)
    handle.close()
    path = Path(handle.name)
    _read_image(value).convert("RGB").save(path)
    return path, path


def _word_boxes(glyphs: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    words = re.findall(r"\S+", text)
    if not words or sum(len(word) for word in words) != len(glyphs):
        return glyphs
    grouped, cursor = [], 0
    for index, word in enumerate(words):
        members, cursor = glyphs[cursor : cursor + len(word)], cursor + len(word)
        grouped.append(
            {
                "index": index,
                "label": word,
                "kind": "word",
                "x0": min(item["x0"] for item in members),
                "x1": max(item["x1"] for item in members),
                "y0": min(item["y0"] for item in members),
                "y1": max(item["y1"] for item in members),
                "confidence": min(item["confidence"] for item in members),
            }
        )
    return grouped


def _glyph_bank(
    trace_svg: str,
    boxes: list[dict[str, Any]],
    sample_text: str,
    unit_count: int = 0,
) -> tuple[str, str, str, str]:
    root = ET.fromstring(trace_svg)
    width, height = int(float(root.get("width", 1))), int(float(root.get("height", 1)))
    ink = "".join(
        ET.tostring(child, encoding="unicode")
        for child in root
        if not (str(child.tag).rsplit("}", 1)[-1] == "rect" and "paper-fill" in str(child.get("class", "")))
    )
    glyphs = []
    for index, box in enumerate(boxes):
        try:
            x0, x1 = sorted((float(box["x0"]), float(box["x1"])))
            y0, y1 = sorted((float(box["y0"]), float(box["y1"])))
        except (KeyError, TypeError, ValueError):
            continue
        if x1 > x0 and y1 > y0:
            glyphs.append(
                {
                    "index": int(box.get("index", index)),
                    "label": str(box.get("ch", "") or ""),
                    "kind": "character",
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                    "confidence": float(box.get("confidence", 0) or 0),
                }
            )
    if not glyphs:
        glyphs = [
            {
                "index": 0,
                "label": str(sample_text or ""),
                "kind": "word",
                "x0": 0.0,
                "x1": float(width),
                "y0": 0.0,
                "y1": float(height),
                "confidence": 0.0,
            }
        ]
    characters = [char for char in sample_text if not char.isspace()]
    cursive = len(characters) > 1 and unit_count > 0 and unit_count < len(characters) * 0.72
    if cursive:
        glyphs = _word_boxes(glyphs, sample_text)
    granularity = "word" if glyphs and glyphs[0]["kind"] == "word" else "character"
    label_height, cursor, bank_height, tiles, records = 17.0, 0.0, 1.0, [], []
    for glyph in glyphs:
        glyph_width, glyph_height = glyph["x1"] - glyph["x0"], glyph["y1"] - glyph["y0"]
        label = html.escape(glyph["label"], quote=True)
        records.append(
            f'<glyph i="{glyph["index"]}" label="{label}" kind="{glyph["kind"]}" x0="{glyph["x0"]:.2f}" x1="{glyph["x1"]:.2f}" '
            f'y0="{glyph["y0"]:.2f}" y1="{glyph["y1"]:.2f}" viewBox="{glyph["x0"]:.2f} {glyph["y0"]:.2f} '
            f'{glyph_width:.2f} {glyph_height:.2f}" confidence="{glyph["confidence"]:.2f}"/>'
        )
        tiles.append(
            f'<svg class="glyph" data-glyph-index="{glyph["index"]}" data-glyph-kind="{glyph["kind"]}" data-label="{label}" x="{cursor:.2f}" y="{label_height:.2f}" '
            f'width="{glyph_width:.2f}" height="{glyph_height:.2f}" viewBox="{glyph["x0"]:.2f} {glyph["y0"]:.2f} '
            f'{glyph_width:.2f} {glyph_height:.2f}" overflow="hidden"><use href="#sample-ink"/></svg>'
            f'<rect class="glyph-boundary" x="{cursor:.2f}" y="{label_height:.2f}" width="{glyph_width:.2f}" height="{glyph_height:.2f}" '
            f'fill="none" stroke="#00e676" stroke-width="1.25" vector-effect="non-scaling-stroke"/>'
            f'<text class="glyph-label" x="{cursor + 1.5:.2f}" y="12.50" fill="#00b94f" font-family="sans-serif" font-size="11">{label}</text>'
        )
        cursor += glyph_width + 8.0
        bank_height = max(bank_height, glyph_height)
    label = html.escape(str(sample_text or ""), quote=True)
    bank_xml = f'<glyph_bank source="segmented_sample" granularity="{granularity}" sample_text="{label}" width="{width}" height="{height}">{"".join(records)}</glyph_bank>'
    bank_width = max(1.0, cursor - 8.0)
    bank_svg = (
        f'<svg width="{bank_width:.2f}" height="{bank_height + label_height:.2f}" viewBox="0 0 {bank_width:.2f} {bank_height + label_height:.2f}" '
        f'xmlns="http://www.w3.org/2000/svg"><g class="glyph-bank">{"".join(tiles)}</g>'
        f'<defs><g id="sample-ink">{ink}</g></defs></svg>'
    )
    return bank_xml, bank_svg, "".join(glyph["label"] for glyph in glyphs if glyph["label"]), granularity


def source_bundle(
    input_image: Any,
    target_text: str,
    sample_text: str = "",
    *,
    provider: str | None = None,
    model: str | None = None,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
) -> dict[str, str]:
    """Trace, annotate, and serialize a reusable glyph bank for one style sample."""
    path, temporary = _source_path(input_image)
    try:
        trace, _ = trace_png_to_svg(path)
        annotation = segment_and_classify_image(
            str(path),
            transcript_hint=sample_text,
            provider=provider,
            model=model,
            thinking_level=thinking_level,
            thinking_enabled=thinking_enabled,
            annotate=bool(provider) and not bool(sample_text),
        )
        text = str(annotation.get("transcript") or sample_text or "")
        bank_xml, bank_svg, chars, granularity = _glyph_bank(
            trace,
            list(annotation.get("boxes", []) or []),
            text or target_text,
            int(annotation.get("unit_count", 0) or 0),
        )
        return {
            "sample_text": text,
            "raw_svg": trace,
            "attachment_xml": f"<handwriting_context>{trace}{bank_xml}</handwriting_context>",
            "visible_svg": trace,
            "excerpt_svg": bank_svg[:24000],
            "prompt_svg": bank_svg[:24000],
            "mode": "sample_trace_context",
            "glyph_bank_xml": bank_xml,
            "glyph_bank_svg": bank_svg,
            "glyph_bank_order": granularity,
            "glyph_bank_chars": chars,
        }
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


__all__ = ["svg_tracer_version", "_read_image", "image_metrics", "source_bundle", "trace_png_to_svg"]
