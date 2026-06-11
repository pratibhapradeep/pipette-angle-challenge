"""Angle measurement: Canny edges -> PCA over edge points -> angle from horizontal."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AxisFit:
    angle_deg: float       # acute angle from horizontal, in [0, 90]
    fit_quality: float     # how strongly edges line up along one axis, in [0, 1]
    edge_density: float    # fraction of pixels that are edge pixels
    n_edge_points: int


_CANNY_LOW = 50
_CANNY_HIGH = 150

# fewer than this and PCA is just fitting noise
_MIN_EDGE_POINTS = 20


def angle_between_line_and_horizontal(direction: np.ndarray) -> float:
    # PCA eigenvectors are sign-ambiguous, so we always take the acute angle
    dx, dy = float(direction[0]), float(direction[1])
    angle = np.degrees(np.arctan2(abs(dy), abs(dx)))
    return float(angle)


def fit_axis_pca(points: np.ndarray) -> tuple[np.ndarray, float]:
    # fit_quality remaps the dominant eigenvalue ratio from [0.5, 1.0] to [0, 1]
    # (0.5 = perfectly round blob with no dominant direction, 1.0 = pure line)
    mean = points.mean(axis=0)
    centered = points - mean
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order

    direction = eigvecs[:, -1]
    total = float(eigvals.sum())
    if total <= 1e-9:
        return direction, 0.0

    dominant_ratio = float(eigvals[-1] / total)
    fit_quality = float(np.clip((dominant_ratio - 0.5) / 0.5, 0.0, 1.0))
    return direction, fit_quality


def measure_angle(crop_bgr: np.ndarray) -> AxisFit | None:
    """Returns None if the crop doesn't have enough edges to fit anything meaningful."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, _CANNY_LOW, _CANNY_HIGH)

    ys, xs = np.nonzero(edges)
    n_points = len(xs)
    edge_density = n_points / float(edges.size)

    if n_points < _MIN_EDGE_POINTS:
        return None

    points = np.column_stack((xs, ys)).astype(np.float64)
    direction, fit_quality = fit_axis_pca(points)
    angle = angle_between_line_and_horizontal(direction)

    return AxisFit(
        angle_deg=angle,
        fit_quality=fit_quality,
        edge_density=float(edge_density),
        n_edge_points=n_points,
    )


def fit_quality_confidence(fit: AxisFit | None) -> float:
    if fit is None:
        return 0.0

    # cap density at ~3% so a very edge-heavy crop doesn't swamp fit_quality
    density_term = float(np.clip(fit.edge_density / 0.03, 0.0, 1.0))
    return float(np.clip(0.85 * fit.fit_quality + 0.15 * density_term, 0.0, 1.0))
