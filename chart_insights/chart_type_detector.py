"""
Lightweight chart-type detection using OpenCV heuristics + OCR clues.

Returns one of: "bar", "line", "pie", "scatter", "area", "unknown"
"""

import re
import cv2
import numpy as np
from .models import ChartMetadata


def detect(image_path: str, metadata: ChartMetadata) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return "unknown"

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Heuristic 1: pie chart via Hough circles ---
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=100,
        param2=30,
        minRadius=min(h, w) // 6,
        maxRadius=min(h, w) // 2,
    )
    ocr_text = " ".join(
        metadata.x_tick_values
        + metadata.y_tick_values
        + metadata.legend_items
        + metadata.detected_values
        + ([metadata.title] if metadata.title else [])
    ).lower()

    pct_matches = len(re.findall(r"\d+%", ocr_text))
    if circles is not None and (len(circles[0]) >= 1 or pct_matches >= 2):
        return "pie"

    # --- Heuristic 2: contour analysis for bars vs lines ---
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rect_count = 0
    point_count = 0
    complex_contour_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (h * w * 0.001):   # ignore tiny noise
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            rect_count += 1
        elif len(approx) > 8:
            complex_contour_count += 1
        if area < (h * w * 0.005):
            point_count += 1

    # --- Heuristic 3: y-axis values suggest numeric range (line/scatter/area) ---
    numeric_y = sum(1 for v in metadata.y_tick_values if re.match(r"-?\d", v))
    time_x = any(
        re.match(r"\d{4}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", v.lower())
        for v in metadata.x_tick_values
    )

    if rect_count >= 3:
        return "bar"

    if time_x and numeric_y >= 2 and complex_contour_count >= 1:
        return "line"

    if point_count >= 10 and rect_count < 3:
        return "scatter"

    if complex_contour_count >= 2 and numeric_y >= 2:
        return "line"

    # --- Heuristic 4: colour-fill ratio for area charts ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturated = cv2.inRange(hsv, (0, 40, 40), (180, 255, 255))
    fill_ratio = cv2.countNonZero(saturated) / (h * w)
    if fill_ratio > 0.25 and complex_contour_count >= 1:
        return "area"

    return "unknown"
