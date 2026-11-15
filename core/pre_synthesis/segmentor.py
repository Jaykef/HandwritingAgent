from __future__ import annotations

import base64
import json
import re
from typing import Any
from collections.abc import Callable

import cv2
import numpy as np

from ..utils.providers import complete_image, get_default_provider


def _hint_chars(text: str) -> list[str]:
    return [ch for ch in str(text or "") if not ch.isspace()]


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch) if ch else 0
    return 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF


def _encode_png(image: np.ndarray) -> dict[str, str]:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode handwriting image.")
    return {"base64": base64.b64encode(data).decode("ascii"), "type": "image/png"}


def _json_response(raw: str) -> Any:
    text = str(raw or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
    return None


def _read_page(
    image: np.ndarray,
    provider: str | None,
    model: str | None,
    thinking_level: str | None,
    thinking_enabled: bool | None,
) -> dict[str, Any]:
    prompt = (
        "Read the exact handwritten text in this image. Preserve letters, digits, punctuation, and spaces. "
        "Return only JSON with transcript and non-space char_count."
    )
    try:
        response = complete_image(
            provider=str(provider or get_default_provider()).lower(),
            model=model,
            image=_encode_png(image),
            prompt=prompt,
            system="You are a precise handwriting OCR engine. Return only valid JSON.",
            max_tokens=256,
            temperature=0,
            retries=1,
            thinking_level=thinking_level,
            thinking_enabled=thinking_enabled,
        )
        data = _json_response(response.text) or {}
        transcript = str(data.get("transcript") or "").strip()
        count = int(data.get("char_count") or len(_hint_chars(transcript)))
        return {"transcript": transcript, "char_count": count, "raw": response.text}
    except Exception:
        return {"transcript": "", "char_count": 0, "raw": ""}


def _paper_color(image: np.ndarray) -> str:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    red, green, blue = np.median(border, axis=0).round().astype(int)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _foreground(image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    paper = np.median(border, axis=0)
    color_distance = np.linalg.norm(rgb.astype(np.float32) - paper, axis=2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    paper_gray = float(np.dot(paper, (0.299, 0.587, 0.114)))
    score = np.maximum(color_distance, np.maximum(0, paper_gray - gray))
    score = np.clip(score, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    minimum = max(2, round(mask.size * 0.000015))
    boxes = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area >= minimum and w > 0 and h > 0:
            boxes.append((x, y, x + w, y + h))
    return boxes


def _line_groups(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    lines: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0])):
        cy, height = (box[1] + box[3]) / 2, box[3] - box[1]
        match = None
        for line in lines:
            center = np.median([(item[1] + item[3]) / 2 for item in line])
            scale = np.median([item[3] - item[1] for item in line])
            if abs(cy - center) <= max(height, scale) * 0.65:
                match = line
                break
        if match is None:
            match = []
            lines.append(match)
        match.append(box)
    return [sorted(line, key=lambda box: box[0]) for line in lines]


def _join_fragments(line: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if len(line) < 2:
        return line
    median_area = float(np.median([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in line]))
    bodies = [box for box in line if (box[2] - box[0]) * (box[3] - box[1]) >= median_area * 0.28]
    groups = [[box] for box in bodies]
    for box in line:
        if box in bodies:
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if groups:
            target = min(
                groups,
                key=lambda group: abs(cx - (group[0][0] + group[0][2]) / 2)
                + 0.25 * abs(cy - (group[0][1] + group[0][3]) / 2),
            )
            target.append(box)
        else:
            groups.append([box])
    return [
        (min(b[0] for b in group), min(b[1] for b in group), max(b[2] for b in group), max(b[3] for b in group))
        for group in groups
    ]


def _split_box(mask: np.ndarray, box: tuple[int, int, int, int], count: int) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = box
    if count <= 1:
        return [box]
    projection = np.count_nonzero(mask[y0:y1, x0:x1], axis=0).astype(np.float32)
    width = x1 - x0
    cuts = []
    for index in range(1, count):
        target = round(index * width / count)
        radius = max(2, round(width / count * 0.35))
        lo, hi = max(1, target - radius), min(width - 1, target + radius)
        cuts.append(lo + int(np.argmin(projection[lo:hi])))
    bounds = [0, *sorted(set(cuts)), width]
    return [(x0 + a, y0, x0 + b, y1) for a, b in zip(bounds, bounds[1:]) if b - a > 1]


def _fit_count(
    mask: np.ndarray, boxes: list[tuple[int, int, int, int]], target: int
) -> list[tuple[int, int, int, int]]:
    boxes = list(boxes)
    while len(boxes) > target > 0:
        pairs = [(max(0, boxes[i + 1][0] - boxes[i][2]), i) for i in range(len(boxes) - 1)]
        _, index = min(pairs)
        a, b = boxes[index : index + 2]
        boxes[index : index + 2] = [(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))]
    while len(boxes) < target and boxes:
        index = max(range(len(boxes)), key=lambda i: boxes[i][2] - boxes[i][0])
        parts = _split_box(mask, boxes[index], 2)
        if len(parts) < 2:
            break
        boxes[index : index + 1] = parts
    return boxes


def _segment_characters_with_boxes(
    image: np.ndarray,
    *,
    transcript_hint: str = "",
    expected_char_count: int | None = None,
    padding: int = 3,
) -> dict[str, Any]:
    height, width = image.shape[:2]
    mask = _foreground(image)
    components = _component_boxes(mask)
    lines = [_join_fragments(line) for line in _line_groups(components)]
    boxes = [box for line in lines for box in line]
    unit_count = len(boxes)
    target = expected_char_count
    if not target:
        target = len(_hint_chars(transcript_hint)) or None
    if target and boxes:
        boxes = _fit_count(mask, boxes, int(target))
    boxes = [box for line in _line_groups(boxes) for box in line]
    crops = []
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        x0, y0 = max(0, x0 - padding), max(0, y0 - padding)
        x1, y1 = min(width, x1 + padding), min(height, y1 + padding)
        crops.append({"index": index, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "image": image[y0:y1, x0:x1].copy()})
    return {
        "width": width,
        "height": height,
        "image": image,
        "boxes": crops,
        "component_count": len(components),
        "unit_count": unit_count,
    }


def _annotated_page(image: np.ndarray, boxes: list[dict[str, Any]]) -> dict[str, str]:
    page = image.copy()
    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = (int(box[key]) for key in ("x0", "y0", "x1", "y1"))
        cv2.rectangle(page, (x0, y0), (x1, y1), (40, 110, 220), 2)
        cv2.putText(page, f"#{index}", (x0, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)
    return _encode_png(page)


def _parse_labels(raw: str, count: int) -> list[str]:
    data = _json_response(raw)
    if isinstance(data, list):
        labels = [
            str(item.get("ch", item.get("label", "")) if isinstance(item, dict) else item).strip() for item in data
        ]
    elif isinstance(data, dict):
        source = data.get("labels", data.get("items", []))
        labels = [
            str(item.get("ch", item.get("label", "")) if isinstance(item, dict) else item).strip() for item in source
        ]
    else:
        labels = []
    return [(labels[i][:48] if i < len(labels) else "") for i in range(count)]


def _label_boxes(
    image: np.ndarray,
    boxes: list[dict[str, Any]],
    hint: str,
    provider: str | None,
    model: str | None,
    responder: Callable | None,
    thinking_level: str | None,
    thinking_enabled: bool | None,
) -> tuple[list[str], dict[str, Any]]:
    count = len(boxes)
    prompt = (
        f"Read each numbered handwriting box independently and return a JSON array with exactly {count} labels in # order. "
        f"Use the complete visible substring if a box contains joined letters. Script hint: {'CJK' if any(_is_cjk_char(ch) for ch in hint) else 'Latin/digits/punctuation'}."
    )
    payload = _annotated_page(image, boxes)
    error = ""
    try:
        if responder:
            raw, resolved = str(responder(payload, prompt, provider, model) or ""), str(model or "")
        else:
            response = complete_image(
                provider=str(provider or get_default_provider()).lower(),
                model=model,
                image=payload,
                prompt=prompt,
                system="You are a precise handwriting OCR engine. Return JSON only.",
                max_tokens=max(512, count * 24),
                temperature=0,
                retries=1,
                thinking_level=thinking_level,
                thinking_enabled=thinking_enabled,
            )
            raw, resolved = str(response.text or ""), str(response.model or model or "")
        labels = _parse_labels(raw, count)
    except Exception as exc:
        raw, resolved, labels = "", str(model or ""), [""] * count
        error = str(exc)
    annotation = {
        "raw_text": raw,
        "parsed_labels": labels,
        "parsed_count": sum(bool(label) for label in labels),
        "expected_count": count,
        "provider": str(provider or ""),
        "model": resolved,
        "request_mode": "annotated_page_single_image",
        "prompt": prompt,
    }
    if error:
        annotation["errors"] = [error]
    return labels, annotation


def segment_and_classify_image(
    image_path: str,
    *,
    transcript_hint: str = "",
    provider: str | None = None,
    model: str | None = None,
    thinking_level: str | None = None,
    thinking_enabled: bool | None = None,
    llm_ocr_responder: Callable[[dict[str, Any], str, str | None, str | None], str] | None = None,
    annotate: bool = True,
) -> dict[str, Any]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read handwriting source image: {image_path}")
    page = (
        _read_page(image, provider, model, thinking_level, thinking_enabled)
        if annotate
        else {"transcript": "", "char_count": 0, "raw": ""}
    )
    source_text = str(page.get("transcript") or "")
    target_count = int(page.get("char_count") or len(_hint_chars(source_text)) or len(_hint_chars(transcript_hint)))
    segmented = _segment_characters_with_boxes(
        image, transcript_hint=source_text or transcript_hint, expected_char_count=target_count or None
    )
    boxes = list(segmented["boxes"])
    labels = (_hint_chars(source_text or transcript_hint) + [""] * len(boxes))[: len(boxes)]
    annotation = {
        "raw_text": str(page.get("raw") or ""),
        "parsed_labels": labels,
        "parsed_count": sum(bool(label) for label in labels),
        "expected_count": len(boxes),
        "provider": str(provider or ""),
        "model": str(model or ""),
        "request_mode": "page_transcript" if annotate else "local_transcript_hint",
    }
    if not any(labels) and annotate and boxes:
        labels, annotation = _label_boxes(
            segmented["image"],
            boxes,
            transcript_hint,
            provider,
            model,
            llm_ocr_responder,
            thinking_level,
            thinking_enabled,
        )
    output_boxes = []
    for box, label in zip(boxes, labels):
        box.pop("image", None)
        output_boxes.append({**box, "ch": label, "confidence": 1.0 if label else 0.0})
    transcript = source_text or transcript_hint or "".join(labels)
    return {
        "width": segmented["width"],
        "height": segmented["height"],
        "image": segmented["image"],
        "boxes": output_boxes,
        "transcript": transcript,
        "labels": labels,
        "ocr_model": "llm_ocr" if annotate else "local_segmentation",
        "ocr_transcript": source_text,
        "classification_strategy": "llm_ocr" if annotate else "local_hint",
        "component_count": segmented["component_count"],
        "unit_count": segmented["unit_count"],
        "paired_alnum_bank": False,
        "llm_ocr_annotation": {
            **annotation,
            "pre_transcript": source_text,
            "pre_char_count": target_count,
            "pre_background_color": _paper_color(image),
            "pre_raw": page.get("raw", ""),
        },
        "background_color": _paper_color(image),
    }
