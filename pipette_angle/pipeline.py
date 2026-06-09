"""Per-frame orchestration: localize -> measure -> confidence.

This is the one place that knows how to combine the classical and
vision-assisted code paths into a single `(angle, confidence)` result, so
both the single-image path (cli.py) and the per-frame video loop (video.py)
share identical confidence semantics.

Confidence design -- the "observability" piece
-----------------------------------------------
- Classical-only mode (the default, `--use-vision` off): confidence blends
  two classical signals -- how cleanly the measured region's edges line up
  into one straight axis (`measure.fit_quality_confidence`) and how
  rod-shaped the localizer believed that region was (`Localization.score`).
  Honest caveat (documented further in README.md): this answers "how clean
  is the geometry we measured", not "did we find the right object" -- a
  purely classical pipeline has no independent way to verify *that*.

- `--use-vision` mode: the vision-assisted angle comes from handing the same
  classical measurement step (`measure.measure_angle` -- Canny edges, PCA
  axis fit) a *VLM-localized* crop instead of (or alongside) the
  classically-localized one (`vision_client.ClaudeVisionLocalizer.locate`,
  which returns the same `Localization` shape the classical localizer does --
  see that module's docstring for why "ask the VLM where, then measure
  classically" is the right division of labor here, including a note on a
  two-point/`arctan2` alternative that was tried, measured, and reverted; the
  full investigation is in APPROACH.md). We *also* run the classical pipeline
  end-to-end as a second, completely independent opinion and compare the two
  angles. Two independently-derived measurements -- produced by the *same*
  deterministic algorithm on two independently-chosen crops -- agreeing is a
  much stronger correctness signal than either one's internal quality score
  alone; it's the closest thing to a correctness check we have without
  ground-truth labels. A large disagreement (delta) pulls confidence down
  even when both estimates individually look clean, surfacing exactly the
  frames a human reviewer should double check. That is the "delta folded into
  confidence" behavior: we don't expose delta as its own column, but it
  directly shapes the number that *is* exposed. The vision-localized crop's
  own pre-cross-check trust signal is blended exactly the way the classical
  crop's is (`0.7 * fit_quality + 0.3 * localizer_score` -- see
  `_classical_measurement` and the vision branch of `measure_frame`, below):
  same yardstick on both sides, by design.
"""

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


# How quickly confidence decays as the vision-assisted and classical angle
# estimates diverge, in degrees (an exponential e-folding scale). A few
# degrees of difference between two independent line fits on the same real
# silhouette is normal (different crops, perspective, pixel noise); tens of
# degrees of difference means at least one path almost certainly locked onto
# the wrong object.
_AGREEMENT_SCALE_DEG = 12.0

# Confidence ceiling applied whenever we have to fall back to a single,
# uncorroborated measurement (vision found nothing, or vision is off and we
# have no cross-check) -- "this number is plausible but unverified".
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
    # A clean line fit inside a *mis*-localized crop (e.g., a box edge) is
    # still a clean line fit -- blend in the localizer's own belief that the
    # region is rod-shaped so that case doesn't read as confidently correct.
    confidence = float(np.clip(0.7 * fit_conf + 0.3 * loc.score, 0.0, 1.0))
    return fit.angle_deg, confidence, loc


def measure_frame(
    frame_bgr: np.ndarray,
    use_vision: bool,
    vision_client=None,
) -> tuple[Measurement, "localize.Localization | None"]:
    """Produce one `(angle, confidence)` result for a single frame.

    Returns `(measurement, vision_localization)`. The second element is the
    region the vision backend localized, when it found one (or None
    otherwise); `video.py` reuses it as an anchor to track the pipette
    classically between sparse vision calls, so it doesn't have to re-run the
    (costly) vision call on every frame -- see `localize.locate_near`.

    `vision_client` is duck-typed as anything exposing
    `locate(frame_bgr) -> localize.Localization | None` (see
    `vision_client.ClaudeVisionLocalizer` -- including its docstring on *why*
    the vision contract is "a region", not landmark points or an angle).
    Accepting it as a parameter -- rather than importing the module directly
    -- keeps this file, and the classical-only default path, free of any
    dependency on the `anthropic` package or network access.

    Design note: the vision-assisted angle here is produced by handing the
    VLM-localized crop to the *exact same* `measure.measure_angle` step the
    classical path uses on its own crop (see `_classical_measurement`, just
    above). `measure.py` is, and remains, "always classical" -- the only
    thing `--use-vision` changes is *which region* gets measured, not *how*.
    That symmetry is what makes the cross-check meaningful: both angles in
    the agreement comparison below come from the same deterministic
    algorithm, so a disagreement says something about *where* one of the two
    backends looked, not about two different measurement philosophies talking
    past each other. (An alternative that broke this symmetry -- asking the
    VLM for two landmark points and computing the angle directly via
    `arctan2`, skipping the crop-and-measure step -- was tried and reverted;
    `vision_client.py`'s docstring and APPROACH.md document why.)
    """
    classical_angle, classical_conf, _classical_loc = _classical_measurement(frame_bgr)

    if not use_vision or vision_client is None:
        return Measurement(angle=classical_angle, confidence=classical_conf), None

    vision_loc = vision_client.locate(frame_bgr)
    if vision_loc is None:
        # Vision came back empty-handed (no pipette found, an unusable box,
        # a parsing/network failure -- all collapse to None, see
        # vision_client.py); fall back to the classical result, but cap
        # confidence to signal "this is the degraded path".
        return Measurement(angle=classical_angle, confidence=min(classical_conf, _UNCORROBORATED_CAP)), None

    vision_fit = measure.measure_angle(localize.crop(frame_bgr, vision_loc.bbox))
    if vision_fit is None:
        # The VLM pointed us somewhere, but that crop didn't contain enough
        # edge structure for a trustworthy fit (e.g., a box that landed on
        # blank bench). Same degraded fallback as "vision found nothing".
        return Measurement(angle=classical_angle, confidence=min(classical_conf, _UNCORROBORATED_CAP)), vision_loc

    vision_fit_conf = measure.fit_quality_confidence(vision_fit)
    # Same blend as `_classical_measurement`, on purpose: how cleanly this
    # crop's edges line up, tempered by how plausible the localizer (here,
    # the VLM-derived box's aspect ratio -- see `vision_client._bbox_score`)
    # believed the region itself to be. Using the identical formula on both
    # backends is what keeps the cross-check below an apples-to-apples
    # comparison rather than two differently-calibrated opinions.
    base_confidence = float(np.clip(0.7 * vision_fit_conf + 0.3 * vision_loc.score, 0.0, 1.0))

    if classical_angle is None:
        # No independent cross-check available this frame; report the
        # vision-assisted number (generally the more trustworthy localizer)
        # at a moderately discounted, "uncorroborated" confidence.
        return Measurement(angle=vision_fit.angle_deg, confidence=_UNCORROBORATED_CAP * base_confidence), vision_loc

    delta = abs(vision_fit.angle_deg - classical_angle)
    agreement = float(np.exp(-delta / _AGREEMENT_SCALE_DEG))
    final_confidence = float(np.clip(base_confidence * agreement, 0.0, 1.0))
    return Measurement(angle=vision_fit.angle_deg, confidence=final_confidence), vision_loc
