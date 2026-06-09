"""Precise angle measurement from a localized pipette region.

This module is intentionally backend-agnostic: it doesn't care whether the
region of interest came from the classical localizer or the vision-assisted
one. Given a crop that (hopefully) contains the pipette shaft, it always uses
deterministic, classical computer-vision steps to produce the final number:

    crop -> edges (Canny) -> dominant axis (PCA on edge points) -> angle

PCA gives us two things for the price of one: the dominant direction of the
edge-point cloud (the shaft axis) *and* a natural fit-quality signal (how much
more variance lies along that axis than across it). A clean, straight pipette
silhouette produces a highly elongated point cloud -> high confidence. A noisy
or empty crop produces a roughly isotropic cloud -> low confidence. That
quality score is what `report.py` turns into the output `confidence` column.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AxisFit:
    """Result of fitting a dominant line to a region's edge pixels."""

    angle_deg: float       # acute angle between the fitted axis and horizontal, in [0, 90]
    fit_quality: float     # in [0, 1]; how strongly the edge points lie along one line
    edge_density: float    # fraction of crop pixels that are edge pixels, in [0, 1]
    n_edge_points: int


# Canny thresholds. The localizer hands us a tight-ish crop, so we can afford
# a fairly sensitive lower threshold without drowning in background texture.
_CANNY_LOW = 50
_CANNY_HIGH = 150

# Below this many edge points, a PCA fit is too noisy to trust; treat the
# region as "nothing found" rather than report a misleadingly precise angle.
_MIN_EDGE_POINTS = 20


def angle_between_line_and_horizontal(direction: np.ndarray) -> float:
    """Acute angle (degrees, in [0, 90]) between a direction vector and the
    horizontal (x) axis.

    A line has no inherent "forward" direction (PCA's leading eigenvector is
    only defined up to a sign), so we report the unsigned acute angle, which
    matches the convention shown in assets/angle.png (the angle swept between
    the pipette shaft and a horizontal reference line at the tube opening).
    """
    dx, dy = float(direction[0]), float(direction[1])
    angle = np.degrees(np.arctan2(abs(dy), abs(dx)))
    return float(angle)


def fit_axis_pca(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a dominant axis to a 2D point cloud via PCA.

    Returns (direction_unit_vector, fit_quality), where fit_quality is the
    fraction of total variance explained by the dominant axis, rescaled from
    its [0.5, 1.0] possible range to [0, 1]. (0.5 = perfectly isotropic blob,
    1.0 = all variance along one line.)
    """
    mean = points.mean(axis=0)
    centered = points - mean
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order

    direction = eigvecs[:, -1]
    total = float(eigvals.sum())
    if total <= 1e-9:
        return direction, 0.0

    dominant_ratio = float(eigvals[-1] / total)  # in [0.5, 1.0]
    fit_quality = float(np.clip((dominant_ratio - 0.5) / 0.5, 0.0, 1.0))
    return direction, fit_quality


def measure_angle(crop_bgr: np.ndarray) -> AxisFit | None:
    """Measure the pipette-vs-horizontal angle within a cropped region.

    Returns None if the crop doesn't contain enough edge structure to support
    a meaningful fit (e.g., a bad localization handed us blank background).
    """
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
    """Map a classical axis fit to a [0, 1] confidence score.

    Combines two signals:
      - fit_quality: how line-like the edge-point cloud is (the dominant
        driver -- a clean diagonal silhouette scores near 1.0).
      - edge_density: a sanity check that the crop contains a non-trivial
        amount of structure at all (guards against confidently fitting a
        line to a handful of stray pixels in an otherwise empty crop).

    `report.py` further blends this with vision/classical agreement when
    `--use-vision` is enabled; see its module docstring.
    """
    if fit is None:
        return 0.0

    # Edge density much above ~2-3% usually indicates a clean, well-cropped
    # silhouette; saturate the density term there so it doesn't dominate.
    density_term = float(np.clip(fit.edge_density / 0.03, 0.0, 1.0))
    return float(np.clip(0.85 * fit.fit_quality + 0.15 * density_term, 0.0, 1.0))
