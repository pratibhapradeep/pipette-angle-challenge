"""Vision-assisted pipette *localization* via the Claude API.

Why a VLM here at all
---------------------
`localize.py` documents two classical heuristics that were tried and found
wanting on this dataset: lab benches are full of long, straight, parallel,
rectangular things (boxes, equipment housings, rack grids, table and shelf
edges) that a shape-only signature can't reliably tell apart from an actual
pipette. What's missing isn't geometric precision -- it's *semantic*
recognition: "that's a pipette" vs. "that's a tip-box lid". That is exactly
the kind of open-set scene understanding a vision-language model is good at
and a hand-tuned heuristic structurally is not.

So this module asks the VLM for exactly the thing it's good at -- "where,
roughly, is the pipette" -- and nothing more: a pixel bounding box. That box
is hand to the *same* classical measurement machinery
(`measure.measure_angle`, Canny edges -> PCA axis fit) that the classical
localizer's box is handed to, in `pipeline.py`. The actual trigonometry never
touches the VLM's output directly; it only uses the VLM to point classical CV
at the right *region*. That division -- "VLM does open-set perception (where
is the object), deterministic CV does geometry (what is its angle)" -- is the
core architectural thesis of this whole tool (see `README.md`).

A detour worth knowing about: direct shaft-endpoint estimation
---------------------------------------------------------------
A later pass explored replacing this bbox-then-crop design with something
that looked, on paper, strictly better: instead of a box, ask the VLM for two
specific pixel points (the tip-tube contact point and a second point up the
shaft) and compute the angle directly via `arctan2`, skipping the crop/edge/
PCA stage entirely -- removing the exact "competing background structure
corrupts the line fit" failure mode that debugging this version's bounding
boxes had surfaced (see APPROACH.md for the full investigation, with debug
images and numbers).

It was implemented, measured, and **reverted**. The short version: asking for
two *exact points* trades a coarse-but-forgiving task (drawing a loose box --
small placement errors barely move the box's centroid or aspect ratio) for a
precise one (placing two pixels whose *small* placement errors get amplified,
undivided, by `arctan2` over a short on-screen baseline -- the visible shaft
segment in these frames is often only ~100-200px long). Repeated calls on the
*identical* still image produced angles spanning ~12 degrees from sampling
noise alone; on full clips the spread was larger still. That's not a prompt-
wording problem -- it's `arctan2` doing exactly what it's supposed to with
inputs that have more pixel-level jitter than the geometry can absorb. The
bbox task has no such amplifier: a box's implied region is forgiving of
exactly the kind of few-pixel placement noise that wrecks a two-point angle.

There's a second, quieter reason this version is the one that shipped:
**apples-to-apples coherence with the confidence model.** `pipeline.py` is
built around the idea that "two independently-derived measurements agreeing"
is the strongest correctness signal available without ground truth. With this
bbox design, *both* the vision-assisted angle and the classical cross-check
angle are produced by the exact same downstream algorithm
(`measure.measure_angle` -- Canny edges, PCA axis fit, the same fit-quality
math) on two independently-chosen crops. That's a genuinely fair comparison:
same yardstick, different inputs. The two-point design would have compared a
raw `arctan2` on two coordinates against a PCA line fit -- two *different*
kinds of estimates, which muddies exactly the signal the confidence model
leans on hardest.

(We also asked, honestly, whether running more evaluation rounds could settle
which design was "really" better empirically, and concluded no: the measured
~10-30 degree call-to-call swings are comparable to or larger than any
plausible true difference between the two designs, and the LLM-as-judge
"ground truth" used to score them is itself a rough VLM angle guess with
unknown error of its own. More rounds would mostly average over noise on both
sides of the comparison, not resolve it. APPROACH.md documents this reasoning
in full -- it's offered there as a worked example of recognizing when an A/B
comparison's noise floor exceeds its effect size, and choosing not to chase
it.)

Operational notes
-----------------
- This module is imported lazily (see cli.py) specifically so that the
  `anthropic` package and an API key are *not* hard requirements -- the tool
  must run on a holdout set with zero setup beyond `pip install -r
  requirements.txt`. `--use-vision` is opt-in.
- One API call per invocation (`locate`); `video.py` is responsible for
  calling it sparingly (see that module's docstring) -- this module does not
  do its own rate limiting or caching.
- A known, honestly-documented side effect of any VLM-in-the-loop stage:
  repeated calls on the same frame can return a slightly different box
  (sampling variance), which can shift which edges `measure.py` sees and
  therefore the reported angle by some amount, run to run. See APPROACH.md
  ("non-determinism in --use-vision mode") for a concrete measurement of how
  much this can move the final number -- it turns out to be a property of
  *any* VLM-in-the-loop design here, not something this particular choice
  introduced or could have dodged.
"""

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

# Long edges compress fine and keep the request small/fast; the model only
# needs to return an approximate region, not pixel-perfect bounds.
_MAX_EDGE_PX = 1024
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

# A returned box's long-side/short-side ratio, rescaled to [0, 1], is used as
# `Localization.score` -- "how rod-like does this region's shape look", the
# same kind of "does this look like the object we're after" question the
# classical localizer asks of its matched edge pair (and the same family of
# "diagnostic trust signal, not a hard gate" role that score plays in
# `pipeline.py`'s confidence blend). A pipette's on-screen silhouette in this
# dataset is consistently elongated; a near-square or wildly sliver-shaped box
# is more likely a partial or contaminated localization.
_MIN_ASPECT = 1.4
_FULL_ASPECT = 4.0


def _bbox_score(bbox: "localize.BBox") -> float:
    _, _, w, h = bbox
    long_side = float(max(w, h))
    short_side = float(max(min(w, h), 1))
    aspect = long_side / short_side
    span = _FULL_ASPECT - _MIN_ASPECT
    return float(np.clip((aspect - _MIN_ASPECT) / span, 0.0, 1.0))


def _resize_for_upload(frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Downscale long edge to `_MAX_EDGE_PX`. Returns (resized, scale) where
    `scale` maps resized-image coordinates back to original-frame coordinates."""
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
    """Thin wrapper exposing `locate(frame_bgr) -> localize.Localization | None`.

    Constructed eagerly (so missing-dependency / missing-API-key problems
    surface immediately at startup, not 40 frames into a video), but each
    `locate` call degrades gracefully: any API or parsing failure (network
    error, rate limit, malformed JSON, an unusable empty/degenerate box, an
    explicit "no pipette here") simply returns None, which `pipeline.py`
    treats as "vision found nothing this frame" and falls back to the
    classical result.

    Returning the same `Localization` shape the classical localizer returns
    (a pixel bbox + a [0, 1] "how plausible does this region look" score) is
    deliberate: it lets `pipeline.py`, `video.py`, and `cli.py` treat the two
    backends identically -- the only thing that differs between
    `--use-vision` on and off is *which* region gets handed to the same
    deterministic measurement step.
    """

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
            # Network errors, rate limits, malformed responses, an unusable
            # box, etc. should all degrade to "no vision result this frame",
            # not crash a run that's otherwise working fine in classical mode.
            return None
