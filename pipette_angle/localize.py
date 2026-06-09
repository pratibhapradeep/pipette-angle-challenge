"""Locate the pipette within a frame, producing a crop region for `measure.py`.

This is the "where is it" half of the pipeline, and the harder half to make
robust: lab benches are full of straight edges (tube-rack grids, equipment
housings, table edges, paper, shelving) that are not the pipette. Run line
detection over a whole raw frame and you'll mostly measure the angle of a
shelf or a rack.

An earlier version of this localizer segmented "bright, low-texture blobs"
on the theory that pipettes are light-colored cylinders. In practice that
signature is too weak: white equipment housings, tube-rack tops, and
tabletops are *also* bright low-texture blobs, often larger and more
prominent than the pipette, so the heuristic kept latching onto background.

This version keys off something more specific to the object's *shape* rather
than its *appearance*: a pipette is a rigid cylinder, and a cylinder's
silhouette is bounded by two long, straight, mutually parallel edges held a
small, constant distance apart (the barrel's diameter). Very few other things
in a lab scene produce that exact signature at a long length scale -- rack
grids produce many *short* parallel edges in a regular array, table/shelf
edges are typically single long edges (not a close parallel pair), and
equipment housings produce rectangles (parallel pairs at right angles to each
other, not an isolated pair). So: detect long line segments (Hough), group
them by orientation, and look for the best-matching close, overlapping,
parallel pair. Its bounding region is the localization; the pair's own
average orientation also gives us a first-pass angle for free, which
`measure.py` then independently re-derives (a nice built-in cross-check).

This remains a heuristic, not a learned detector -- it can still be fooled by
e.g. a marker pen or a rack edge that happens to produce a long, tight,
parallel pair. That residual brittleness is precisely the gap
`vision_client.py` is designed to close when `--use-vision` is enabled (see
that module's docstring). Both backends return the same shape (a pixel
bounding box) so `video.py`/`cli.py` don't need to know which produced it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# A bounding box in pixel coordinates: (x, y, width, height).
BBox = tuple[int, int, int, int]


@dataclass
class Localization:
    bbox: BBox
    score: float          # heuristic "how pipette-like" score, in [0, 1]; for diagnostics/logging
    angle_hint: float | None  # orientation (degrees from horizontal, in [0, 90]) implied by the
                              # matched edge pair, if any -- a free cross-check for measure.py's fit


# Long-segment detection. Thresholds are expressed relative to the image's
# diagonal so the same heuristic behaves consistently across the dataset's
# 1280x720 stills and 1920x1080 video frames (and whatever resolution the
# holdout set uses).
_MIN_SEGMENT_FRAC = 0.06     # a candidate "rod" edge must span at least this fraction of the diagonal
_MAX_GAP_FRAC = 0.01         # Hough: bridge small gaps within a single edge

# Parallel-pair acceptance window, also diagonal-relative.
_ANGLE_TOL_DEG = 6.0         # how close two segments' orientations must be to call them "parallel"
_MIN_SEPARATION_FRAC = 0.0015   # smallest plausible barrel width (rules out a single double-detected edge)
_MAX_SEPARATION_FRAC = 0.035    # largest plausible barrel width (rules out unrelated, distant edges)
_MIN_OVERLAP = 0.45          # the two edges must overlap along their shared direction by at least this fraction

# Padding added around the matched pair's bounding box before cropping, so
# the measurement step sees the full barrel cross-section plus some context.
_PAD_FRAC = 0.25


def _segment_angle_deg(seg: tuple[int, int, int, int]) -> float:
    """Orientation of a segment in [0, 180), independent of endpoint order."""
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _segment_length(seg: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return math.hypot(x2 - x1, y2 - y1)


def _project(seg: tuple[int, int, int, int], angle_deg: float) -> tuple[float, float, float]:
    """Project a segment's endpoints onto a (direction, normal) frame at the
    given angle. Returns (along_min, along_max, across_mean): the segment's
    span along the shared direction, and its mean offset along the normal
    (i.e., its perpendicular position relative to the origin).
    """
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

            # Compare orientations on a circle of period 180 degrees.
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

            # Static scene furniture (benches, shelves, boxes, rack grids)
            # tends to be axis-aligned in frame; a hand-held pipette is
            # actively angled. Favor candidates whose orientation sits away
            # from 0 deg/90 deg -- a weak, generalizable prior (it doesn't
            # assume any particular angle, just "not axis-aligned").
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
    """Convert a [0, 180) line orientation to the acute angle from horizontal,
    in [0, 90], matching the convention used throughout (see measure.py)."""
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
    """Find the most pipette-like long-parallel-edge-pair in a frame.

    Returns None if no plausible "rod" signature is found (e.g., a fully
    occluded or out-of-frame view, or a very low-texture/blurry frame).
    """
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
    """Re-localize within a neighborhood of a previously known bbox.

    Used by `video.py` to track the pipette across frames between sparse
    vision calls: rerunning the full-frame search every frame is wasted work
    once we roughly know where the object is, and constraining the search
    window also makes the heuristic itself more reliable (far fewer
    competing background segments to be confused by).
    """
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
