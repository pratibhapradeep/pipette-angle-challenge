"""Pipette localization — finds a bounding box around the pipette in a frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# (x, y, width, height) in pixels
BBox = tuple[int, int, int, int]


@dataclass
class Localization:
    bbox: BBox
    score: float          # how "pipette-like" the region looks, in [0, 1]
    angle_hint: float | None  # rough tilt angle implied by the matched edge pair


# All thresholds are relative to the frame diagonal so the same values work
# at both 720p and 1080p without retuning.
_MIN_SEGMENT_FRAC = 0.06     # candidate edge must span at least this fraction of the diagonal
_MAX_GAP_FRAC = 0.01         # Hough: bridge gaps this small within a single edge

_ANGLE_TOL_DEG = 6.0         # how close two segments' angles must be to count as "parallel"
_MIN_SEPARATION_FRAC = 0.0015   # minimum plausible barrel width (filters double-detected edges)
_MAX_SEPARATION_FRAC = 0.035    # maximum plausible barrel width (filters unrelated distant edges)
_MIN_OVERLAP = 0.45          # the two edges must overlap by at least this fraction of the shorter one

_PAD_FRAC = 0.25             # padding added around the matched pair before cropping


def _segment_angle_deg(seg: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _segment_length(seg: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return math.hypot(x2 - x1, y2 - y1)


def _project(seg: tuple[int, int, int, int], angle_deg: float) -> tuple[float, float, float]:
    """Project segment endpoints into (along-axis, across-axis) frame.
    Returns (along_min, along_max, across_mean) for overlap and separation checks."""
    theta = math.radians(angle_deg)
    d = (math.cos(theta), math.sin(theta))
    n = (-math.sin(theta), math.cos(theta))
    x1, y1, x2, y2 = seg
    a1, c1 = x1 * d[0] + y1 * d[1], x1 * n[0] + y1 * n[1]
    a2, c2 = x2 * d[0] + y2 * d[1], x2 * n[0] + y2 * n[1]
    return min(a1, a2), max(a1, a2), (c1 + c2) / 2.0


def _detect_long_segments(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    diag = math.hypot(*gray.shape[:2])
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=int(diag * _MIN_SEGMENT_FRAC),
        maxLineGap=int(diag * _MAX_GAP_FRAC) + 1,
    )
    if lines is None:
        return []
    return [tuple(int(v) for v in line[0]) for line in lines]


@dataclass
class _PairCandidate:
    score: float
    bbox: BBox
    angle_hint: float


def _best_parallel_pair(segments: list[tuple[int, int, int, int]], diag: float) -> _PairCandidate | None:
    if len(segments) < 2:
        return None

    min_sep = diag * _MIN_SEPARATION_FRAC
    max_sep = diag * _MAX_SEPARATION_FRAC

    best: _PairCandidate | None = None
    n = len(segments)
    for i in range(n):
        seg_a = segments[i]
        angle_a = _segment_angle_deg(seg_a)
        len_a = _segment_length(seg_a)
        for j in range(i + 1, n):
            seg_b = segments[j]
            angle_b = _segment_angle_deg(seg_b)

            angle_diff = abs(angle_a - angle_b)
            angle_diff = min(angle_diff, 180.0 - angle_diff)
            if angle_diff > _ANGLE_TOL_DEG:
                continue

            mean_angle = angle_a if len_a >= _segment_length(seg_b) else angle_b
            a_min, a_max, a_across = _project(seg_a, mean_angle)
            b_min, b_max, b_across = _project(seg_b, mean_angle)

            separation = abs(a_across - b_across)
            if not (min_sep <= separation <= max_sep):
                continue

            overlap = max(0.0, min(a_max, b_max) - max(a_min, b_min))
            shorter_span = min(a_max - a_min, b_max - b_min)
            if shorter_span <= 0:
                continue
            overlap_frac = overlap / shorter_span
            if overlap_frac < _MIN_OVERLAP:
                continue

            len_b = _segment_length(seg_b)
            combined_len = (len_a + len_b) / 2.0
            length_term = min(1.0, combined_len / diag / 0.5)

            # lab furniture tends to be axis-aligned; a hand-held pipette is usually
            # off-axis — mild bonus for non-horizontal, non-vertical pairs
            to_horizontal = _angle_hint_to_horizontal(mean_angle)
            off_axis_term = min(to_horizontal, 90.0 - to_horizontal) / 45.0

            score = 0.45 * length_term + 0.25 * overlap_frac + 0.30 * off_axis_term

            if best is None or score > best.score:
                xs = [seg_a[0], seg_a[2], seg_b[0], seg_b[2]]
                ys = [seg_a[1], seg_a[3], seg_b[1], seg_b[3]]
                bbox = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
                best = _PairCandidate(score=score, bbox=bbox, angle_hint=mean_angle)

    return best


def _angle_hint_to_horizontal(angle_deg_0_180: float) -> float:
    # convert [0, 180) line orientation to acute angle from horizontal in [0, 90]
    a = angle_deg_0_180 % 180.0
    return a if a <= 90.0 else 180.0 - a


def _pad_bbox(bbox: BBox, frame_shape: tuple[int, int]) -> BBox:
    x, y, w, h = bbox
    height, width = frame_shape
    pad_x = int(round(max(w, 1) * _PAD_FRAC))
    pad_y = int(round(max(h, 1) * _PAD_FRAC))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + w + pad_x)
    y1 = min(height, y + h + pad_y)
    return (x0, y0, x1 - x0, y1 - y0)


def classical_locate(frame_bgr: np.ndarray) -> Localization | None:
    """Returns None if no convincing parallel-edge pair is found."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    diag = math.hypot(*gray.shape[:2])

    segments = _detect_long_segments(gray)
    pair = _best_parallel_pair(segments, diag)
    if pair is None:
        return None

    padded = _pad_bbox(pair.bbox, gray.shape)
    return Localization(
        bbox=padded,
        score=pair.score,
        angle_hint=_angle_hint_to_horizontal(pair.angle_hint),
    )


def crop(frame_bgr: np.ndarray, bbox: BBox) -> np.ndarray:
    x, y, w, h = bbox
    return frame_bgr[y : y + h, x : x + w]


def locate_near(frame_bgr: np.ndarray, last_bbox: BBox, search_pad_frac: float = 0.6) -> Localization | None:
    """Classical locate within a padded window around a known position.
    Much more reliable than a cold full-frame search — far fewer competing
    background edges inside a small window."""
    height, width = frame_bgr.shape[:2]
    x, y, w, h = last_bbox
    pad_x = int(round(w * search_pad_frac))
    pad_y = int(round(h * search_pad_frac))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + w + pad_x)
    y1 = min(height, y + h + pad_y)

    window = frame_bgr[y0:y1, x0:x1]
    if window.size == 0:
        return None

    found = classical_locate(window)
    if found is None:
        return None

    fx, fy, fw, fh = found.bbox
    return Localization(bbox=(fx + x0, fy + y0, fw, fh), score=found.score, angle_hint=found.angle_hint)
