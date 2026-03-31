"""
OpenCV + EasyOCR preprocessing pipeline.

Loads a chart image, extracts all text with bounding boxes via EasyOCR,
then spatially classifies text into zones: title, x-axis, y-axis, legend,
and floating data values.
"""

import re
import cv2
import numpy as np
from .models import ChartMetadata

# EasyOCR reader is expensive to initialise — create once per process.
_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], verbose=False)
    return _reader


def _bbox_center(bbox):
    """Return (cx, cy) for an EasyOCR bbox (list of 4 corner points)."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return sum(xs) / 4, sum(ys) / 4


def extract_metadata(image_path: str) -> ChartMetadata:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image at {image_path!r}")

    h, w = img.shape[:2]
    reader = _get_reader()

    # EasyOCR works better on a slightly enlarged image for small text
    scale = 2.0 if max(h, w) < 800 else 1.0
    if scale != 1.0:
        img_ocr = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        img_ocr = img

    results = reader.readtext(img_ocr)  # [(bbox, text, conf), ...]

    # Normalise coordinates back to original image space
    if scale != 1.0:
        results = [
            ([[p[0] / scale, p[1] / scale] for p in bbox], text, conf)
            for bbox, text, conf in results
        ]

    # Zone thresholds (fractions of image dimensions)
    title_zone_y = h * 0.15
    xaxis_zone_y = h * 0.85
    yaxis_zone_x = w * 0.15
    legend_zone_x = w * 0.75

    title_candidates: list[str] = []
    x_labels: list[tuple[float, str]] = []   # (cx, text)
    y_labels: list[tuple[float, str]] = []   # (cy, text)
    legend_items: list[str] = []
    data_values: list[str] = []

    _numeric_re = re.compile(r"^-?\d[\d,.%kKmMbBtT]*$")

    for bbox, text, conf in results:
        if conf < 0.3 or not text.strip():
            continue
        text = text.strip()
        cx, cy = _bbox_center(bbox)

        in_title = cy < title_zone_y and cx > yaxis_zone_x
        in_xaxis = cy > xaxis_zone_y and cx > yaxis_zone_x
        in_yaxis = cx < yaxis_zone_x
        in_legend = cx > legend_zone_x and cy < xaxis_zone_y

        if in_title:
            title_candidates.append(text)
        elif in_xaxis:
            x_labels.append((cx, text))
        elif in_yaxis:
            y_labels.append((cy, text))
        elif in_legend:
            legend_items.append(text)
        else:
            # Floating text in the chart body (data labels, etc.)
            if _numeric_re.match(text):
                data_values.append(text)

    # Sort axis labels by position so they read left-to-right / bottom-to-top
    x_labels.sort(key=lambda t: t[0])
    y_labels.sort(key=lambda t: t[1], reverse=True)  # top of axis = high values

    x_tick_values = [t for _, t in x_labels]
    y_tick_values = [t for _, t in y_labels]

    # Heuristically split x_tick_values into axis label vs tick values.
    # The axis label is usually one long non-numeric string; ticks are many short ones.
    x_axis_label = None
    if x_tick_values and len(x_tick_values) == 1 and not _numeric_re.match(x_tick_values[0]):
        x_axis_label = x_tick_values.pop(0)

    y_axis_label = None
    if y_tick_values and len(y_tick_values) == 1 and not _numeric_re.match(y_tick_values[0]):
        y_axis_label = y_tick_values.pop(0)

    title = " ".join(title_candidates) if title_candidates else None

    return ChartMetadata(
        title=title,
        x_axis_label=x_axis_label,
        y_axis_label=y_axis_label,
        x_tick_values=x_tick_values[:20],   # cap to avoid token bloat
        y_tick_values=y_tick_values[:20],
        legend_items=legend_items[:10],
        detected_values=list(set(data_values))[:30],
    )
