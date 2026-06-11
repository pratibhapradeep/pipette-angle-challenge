"""Orchestrates localize -> measure -> confidence for a single frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import localize, measure


@dataclass
class Measurement:
    angle: float | None
    confidence: float

    def angle_str(self) -> str:
        return "" if self.angle is None else f"{self.angle:.2f}"


# confidence decays exponentially as the two angle estimates diverge;
# this is the e-folding scale — a few degrees apart is normal, tens of
# degrees apart means at least one path locked onto the wrong object
_AGREEMENT_SCALE_DEG = 12.0

# cap for single uncorroborated measurements — "probably fine but unverified"
_UNCORROBORATED_CAP = 0.6


def _classical_measurement(
    frame_bgr: np.ndarray,
) -> tuple[float | None, float, "localize.Localization | None"]:
    loc = localize.classical_locate(frame_bgr)
    if loc is None:
        return None, 0.0, None

    fit = measure.measure_angle(localize.crop(frame_bgr, loc.bbox))
    if fit is None:
        return None, 0.0, loc

    fit_conf = measure.fit_quality_confidence(fit)
    # blend fit quality with localizer score — a clean fit on the wrong object
    # (e.g. a box edge) should still get partially discounted
    confidence = float(np.clip(0.7 * fit_conf + 0.3 * loc.score, 0.0, 1.0))
    return fit.angle_deg, confidence, loc


def measure_frame(
    frame_bgr: np.ndarray,
    use_vision: bool,
    vision_client=None,
) -> tuple[Measurement, "localize.Localization | None"]:
    """Returns (measurement, vision_localization).

    vision_client is duck-typed as anything with locate(frame_bgr) ->
    Localization | None. Passed in rather than imported so this file (and
    the default classical path) never touches the anthropic package.
    """
    classical_angle, classical_conf, _classical_loc = _classical_measurement(frame_bgr)

    if not use_vision or vision_client is None:
        return Measurement(angle=classical_angle, confidence=classical_conf), None

    vision_loc = vision_client.locate(frame_bgr)
    if vision_loc is None:
        # vision came back empty — fall back to classical but signal lower trust
        return Measurement(angle=classical_angle, confidence=min(classical_conf, _UNCORROBORATED_CAP)), None

    vision_fit = measure.measure_angle(localize.crop(frame_bgr, vision_loc.bbox))
    if vision_fit is None:
        # VLM found a region but it had no useful edges in it
        return Measurement(angle=classical_angle, confidence=min(classical_conf, _UNCORROBORATED_CAP)), vision_loc

    vision_fit_conf = measure.fit_quality_confidence(vision_fit)
    # same blend formula as classical — keeps the two-way comparison apples-to-apples
    base_confidence = float(np.clip(0.7 * vision_fit_conf + 0.3 * vision_loc.score, 0.0, 1.0))

    if classical_angle is None:
        return Measurement(angle=vision_fit.angle_deg, confidence=_UNCORROBORATED_CAP * base_confidence), vision_loc

    delta = abs(vision_fit.angle_deg - classical_angle)
    agreement = float(np.exp(-delta / _AGREEMENT_SCALE_DEG))
    final_confidence = float(np.clip(base_confidence * agreement, 0.0, 1.0))
    return Measurement(angle=vision_fit.angle_deg, confidence=final_confidence), vision_loc
