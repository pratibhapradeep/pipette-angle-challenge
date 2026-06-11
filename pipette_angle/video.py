"""Frame-by-frame video processing."""

from __future__ import annotations

from typing import Iterator

from . import localize, measure, pipeline

# ~2x per second at 30fps — frequent enough that the pipette won't drift far
_VISION_RESAMPLE_INTERVAL = 15

# confidence decays slightly per tracked frame; floor stops it collapsing entirely
_TRACKING_DECAY_PER_FRAME = 0.03
_TRACKING_DECAY_FLOOR = 0.3


def _track_and_measure(frame_bgr, anchor_bbox) -> tuple[float | None, float, "localize.BBox"]:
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
    frame_idx = 0
    anchor_bbox = None
    frames_since_anchor = _VISION_RESAMPLE_INTERVAL  # triggers vision on the very first frame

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
            # no anchor yet (vision off, or first vision call returned nothing)
            result, _ = pipeline.measure_frame(frame, use_vision=False)
            frames_since_anchor += 1
            yield frame_idx, result

        frame_idx += 1
