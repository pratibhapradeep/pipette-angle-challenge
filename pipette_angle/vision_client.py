"""Claude vision API wrapper — asks where the pipette is, returns a bounding box."""

from __future__ import annotations

import base64
import json
import os
import re

import cv2
import numpy as np

from . import localize

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 512

_MAX_EDGE_PX = 1024  # downscale before upload — the model only needs rough coordinates
_JPEG_QUALITY = 85

_PROMPT = """\
This is a frame from a lab video showing someone using a pipette over a tube.

Find the PIPETTE -- the hand-held liquid-dispensing instrument (a slim \
cylindrical body, often with a colored plunger button on top and a narrow \
conical tip at the bottom) -- NOT a stand, rack, tip box, cable, or any other \
piece of benchtop equipment, even where one of those overlaps or sits near \
the pipette in the frame.

Return a pixel bounding box around the pipette's visible body and tip. Make \
it as tight as you reasonably can -- enough to contain the whole visible \
instrument, but not so loose that it swallows large amounts of surrounding \
bench, hand, or equipment.

Reply with ONLY a JSON object of this exact form:
{"found": true, "bbox": {"x": <left px>, "y": <top px>, "width": <px>, "height": <px>}}

If no pipette is visible in the frame, reply with exactly: {"found": false}
"""

_JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)

# pipette boxes tend to be elongated; score based on aspect ratio so
# a near-square box (likely a mis-localization) gets lower trust
_MIN_ASPECT = 1.4
_FULL_ASPECT = 4.0


def _bbox_score(bbox: "localize.BBox") -> float:
    _, _, w, h = bbox
    long_side = float(max(w, h))
    short_side = float(max(min(w, h), 1))
    aspect = long_side / short_side
    return float(np.clip((aspect - _MIN_ASPECT) / (_FULL_ASPECT - _MIN_ASPECT), 0.0, 1.0))


def _resize_for_upload(frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns (resized_frame, scale) where scale maps resized coords back to original."""
    h, w = frame_bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= _MAX_EDGE_PX:
        return frame_bgr, 1.0

    scale = _MAX_EDGE_PX / float(long_edge)
    resized = cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, 1.0 / scale


def _encode_jpeg_b64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise RuntimeError("failed to JPEG-encode frame for vision API upload")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_bbox_response(text: str, scale: float, frame_shape: tuple[int, int]) -> "localize.Localization | None":
    match = _JSON_PATTERN.search(text)
    if not match:
        return None

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if data.get("found") is False:
        return None

    try:
        raw = data["bbox"]
        x = float(raw["x"]) * scale
        y = float(raw["y"]) * scale
        w = float(raw["width"]) * scale
        h = float(raw["height"]) * scale
    except (KeyError, TypeError, ValueError):
        return None

    if w <= 0 or h <= 0:
        return None

    height, width = frame_shape
    x0 = float(np.clip(x, 0, width - 1))
    y0 = float(np.clip(y, 0, height - 1))
    x1 = float(np.clip(x + w, x0 + 1, width))
    y1 = float(np.clip(y + h, y0 + 1, height))

    bbox = (int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0)))
    return localize.Localization(bbox=bbox, score=_bbox_score(bbox), angle_hint=None)


class ClaudeVisionLocalizer:
    """Wraps the Claude API call. Constructed eagerly so a missing key fails
    at startup, not mid-run. Each locate() call degrades to None on any error."""

    def __init__(self, api_key: str | None = None, model: str = _MODEL):
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "the `anthropic` package is required for --use-vision "
                "(pip install anthropic)"
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "--use-vision requires an ANTHROPIC_API_KEY environment variable"
            )

        self._client = anthropic.Anthropic(api_key=key)
        self._model = model

    def locate(self, frame_bgr: np.ndarray) -> "localize.Localization | None":
        try:
            resized, scale = _resize_for_upload(frame_bgr)
            image_b64 = _encode_jpeg_b64(resized)

            response = self._client.messages.create(
                model=self._model,
                max_tokens=_MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image_b64,
                                },
                            },
                            {"type": "text", "text": _PROMPT},
                        ],
                    }
                ],
            )
            text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
            return _parse_bbox_response(text, scale, frame_bgr.shape[:2])
        except Exception:
            return None
