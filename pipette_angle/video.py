"""Frame-by-frame video processing.

Classical-only mode (the default) is the simple case: every frame is
independent, so we just run `pipeline.measure_frame` on each one.

`--use-vision` mode is more interesting from a cost-engineering standpoint.
A 2-second/30fps clip is ~60 frames; calling a vision API on every single one
is slow, expensive, and a real rate-limit risk during a timed evaluation --
for what is mostly redundant information, since a hand-held pipette doesn't
teleport between adjacent frames. So we use the standard "detect periodically,
track cheaply in between" pattern:

  - every `_VISION_RESAMPLE_INTERVAL` frames, run the full hybrid pipeline
    (vision localization + classical cross-check, see pipeline.py) to
    (re-)anchor a verified region of interest;
  - on the frames in between, reuse that anchor and track it with the cheap,
    free classical localizer constrained to a neighborhood of the last known
    position (`localize.locate_near`) -- which is also *more* reliable than a
    cold full-frame search, since there's far less competing background
    clutter inside a small search window.

Tracked frames don't get a fresh vision cross-check, so their confidence is
discounted by how many frames have elapsed since the last verified anchor --
an explicit "this is extrapolated, trust it a little less" signal that decays
the further we coast from solid ground.
"""

from __future__ import annotations

from typing import Iterator

from . import localize, measure, pipeline

# At 30fps this resamples roughly twice a second -- frequent enough that a
# hand-held pipette won't have drifted far, sparse enough that a 60-frame
# clip costs ~4 vision calls rather than 60.
_VISION_RESAMPLE_INTERVAL = 15

# Per-frame confidence multiplier while coasting on a tracked (not freshly
# vision-verified) ROI, floored so confidence doesn't collapse to zero just
# because a few frames have passed.
_TRACKING_DECAY_PER_FRAME = 0.03
_TRACKING_DECAY_FLOOR = 0.3


def _track_and_measure(frame_bgr, anchor_bbox) -> tuple[float | None, float, "localize.BBox"]:
    """Classical-only measurement using a previously vision-anchored ROI."""
    loc = localize.locate_near(frame_bgr, anchor_bbox)
    bbox = loc.bbox if loc is not None else anchor_bbox

    fit = measure.measure_angle(localize.crop(frame_bgr, bbox))
    if fit is None:
        return None, 0.0, bbox

    conf = measure.fit_quality_confidence(fit)
    if loc is not None:
        conf = float(0.7 * conf + 0.3 * loc.score)
    return fit.angle_deg, conf, bbox


def process(capture, use_vision: bool, vision_client=None) -> Iterator[tuple[int, "pipeline.Measurement"]]:
    """Yield `(frame_index, Measurement)` for every frame in `capture`."""
    frame_idx = 0
    anchor_bbox = None
    # Force a vision call on the very first frame that needs one.
    frames_since_anchor = _VISION_RESAMPLE_INTERVAL

    use_vision = use_vision and vision_client is not None

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        if use_vision and frames_since_anchor >= _VISION_RESAMPLE_INTERVAL:
            result, vision_loc = pipeline.measure_frame(frame, use_vision=True, vision_client=vision_client)
            frames_since_anchor = 0
            if vision_loc is not None:
                anchor_bbox = vision_loc.bbox
            yield frame_idx, result

        elif anchor_bbox is not None:
            angle, conf, bbox = _track_and_measure(frame, anchor_bbox)
            anchor_bbox = bbox
            frames_since_anchor += 1
            decay = max(_TRACKING_DECAY_FLOOR, 1.0 - _TRACKING_DECAY_PER_FRAME * frames_since_anchor)
            yield frame_idx, pipeline.Measurement(angle=angle, confidence=conf * decay)

        else:
            # No anchor yet -- vision is off, or the first vision call came
            # back empty-handed. Fall back to the plain classical pipeline
            # for this frame and try again on the next vision-eligible one.
            result, _ = pipeline.measure_frame(frame, use_vision=False)
            frames_since_anchor += 1
            yield frame_idx, result

        frame_idx += 1
