#!/usr/bin/env python3
"""evaluate.py -- LLM-as-judge sanity check for pipette-angle predictions.

A standalone QA harness, separate from the `pipette_angle` package: it
imports that package as a library to reuse the actual detector (so it's
checking the real tool, not a reimplementation of it), but is not part of
the CLI and doesn't modify or depend on any of its internals. It has its own
purpose -- "does this prediction look right to an independent observer?" --
and its own (heavier, judge-only) hard dependency on the Claude API, which is
exactly why it's kept out of the main tool: the main tool has to run with
zero setup on a holdout set; this harness's entire reason for existing *is*
calling an LLM.

Why an LLM judge at all
-----------------------
We have no ground-truth angle labels for this dataset. A classic way to get
*some* external signal under that constraint is "LLM-as-judge": ask a
strong vision model, independently, "does this number look right for what
you see in this image?" It won't produce a precise number any better than
our own pipeline (see vision_client.py's docstring on why we don't ask a VLM
for precise angles) -- but "does ~87 degrees look like a steep, near-vertical
pipette in this photo, or like something's clearly off?" is a coarse
plausibility check well within a VLM's strengths, and a genuinely useful
second opinion to triage which predictions deserve a closer human look.

What it does
------------
For each image/video file directly inside a folder:
  1. Runs the real `pipette_angle` detector to get (angle, confidence).
     - For a video, there is no single "ground truth" angle for the whole
       clip (the person is actively moving the pipette -- the angle
       legitimately changes frame to frame). Asking the judge to verify an
       arbitrary frame's number would mostly test that frame's luck. Instead
       we report -- and have the judge verify -- the *highest-confidence*
       frame: i.e., "is our single most-trusted measurement from this clip
       actually any good?", which is the most meaningful one-row summary of
       a video this harness can produce.
  2. Sends {that frame's image, the predicted angle} to Claude (vision) and
     asks for an independent correct / plausible / wrong verdict plus a
     brief explanation.
  3. Writes filename, predicted_angle, confidence, llm_verdict, llm_reasoning.

Usage
-----
    python evaluate.py path/to/folder/
    python evaluate.py path/to/folder/ -o eval_results.csv
    python evaluate.py path/to/folder/ --use-vision -o eval_results.csv

`--use-vision` controls the *detector* (mirrors the main CLI flag, so you can
generate one report for the classical-only pipeline and another for the
vision-assisted one, and compare how the judge rates each -- useful raw
material for exactly the kind of comparison the README discusses). The judge
itself always uses the Claude vision API regardless of this flag; that's the
whole point of the script.

Requires (beyond the base requirements.txt):
    pip install anthropic
    export ANTHROPIC_API_KEY=...
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from pipette_angle import pipeline, video
from pipette_angle.vision_client import ClaudeVisionLocalizer

_JUDGE_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 512

# Kept deliberately consistent with vision_client.py's encoding choices, but
# duplicated rather than imported -- this script is meant to stand on its
# own even if that module's internals change.
_MAX_EDGE_PX = 1024
_JPEG_QUALITY = 85

_JUDGE_PROMPT = """\
This frame is from a lab video of someone using a pipette over a tube.

An automated tool measured the angle between the pipette's shaft and a \
horizontal reference line at the tube opening (the acute angle, in degrees, \
between the pipette and horizontal where it meets the tube -- think of a \
protractor laid flat at the rim) as approximately {angle:.1f} degrees.

Independently judge, from what you can actually see in the image, whether \
{angle:.1f} degrees is a believable estimate of that angle. A near-vertical \
pipette should read close to 90; a near-horizontal one close to 0.

Reply with ONLY a JSON object of this exact form:
{{"verdict": "correct" | "plausible" | "wrong", "reasoning": "<one or two sentence explanation of what you observe and why this number does or doesn't match it>"}}

Guidance: "correct" if the number closely matches what you observe; \
"plausible" if it's in the right ballpark but you're not fully certain (or \
the pipette/tube/contact point are partly ambiguous); "wrong" if it clearly \
contradicts what you see (e.g., off by tens of degrees, or the geometry the \
tool seems to be describing doesn't match this frame at all).
"""

_JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)

_VERDICTS = {"correct", "plausible", "wrong"}


# --------------------------------------------------------------------------
# Input discovery / probing (deliberately small, local re-implementations --
# see module docstring on why this script avoids reaching into cli.py).
# --------------------------------------------------------------------------

def _discover_inputs(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )


def _probe(path: Path):
    """Returns ("image", ndarray) | ("video", VideoCapture) | (None, None)."""
    img = cv2.imread(str(path))
    if img is not None:
        return "image", img

    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return "video", cap
    cap.release()
    return None, None


def _grab_frame(path: Path, frame_idx: int) -> np.ndarray | None:
    """Re-open a video and pull out a single frame by index.

    Used to retrieve the *image* for the representative frame chosen after a
    full pass over the clip's measurements (see _pick_representative) --
    cheaper and far less memory-hungry than holding every decoded frame from
    a 60-frame/1080p clip in memory just in case it turns out to be the best.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _pick_representative(
    measurements: list[tuple[int, "pipeline.Measurement"]],
) -> tuple[int, "pipeline.Measurement"] | None:
    """Choose the single frame that best represents a video for this report.

    We pick the highest-confidence frame with a non-empty angle. Rationale
    is in the module docstring: a clip's angle legitimately varies over time,
    so there's no canonical "the" angle to report or verify for the whole
    file -- but "is our single most-trusted measurement actually trustworthy"
    is a well-defined, meaningful question, and exactly what an LLM judge can
    sanity-check against the corresponding frame image.
    """
    valid = [(idx, m) for idx, m in measurements if m.angle is not None]
    if not valid:
        return None
    return max(valid, key=lambda pair: pair[1].confidence)


# --------------------------------------------------------------------------
# LLM-as-judge
# --------------------------------------------------------------------------

def _resize_for_upload(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= _MAX_EDGE_PX:
        return frame_bgr
    scale = _MAX_EDGE_PX / float(long_edge)
    return cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _encode_jpeg_b64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise RuntimeError("failed to JPEG-encode frame for judge upload")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_verdict(text: str) -> tuple[str, str]:
    match = _JSON_PATTERN.search(text)
    if not match:
        return "error", f"could not find JSON in judge response: {text[:200]!r}"

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "error", f"could not parse judge response as JSON: {text[:200]!r}"

    verdict = str(data.get("verdict", "")).strip().lower()
    reasoning = str(data.get("reasoning", "")).strip()
    if verdict not in _VERDICTS:
        return "error", f"unexpected verdict {verdict!r}; raw response: {text[:200]!r}"
    return verdict, reasoning


def judge_angle(client, frame_bgr: np.ndarray, predicted_angle: float) -> tuple[str, str]:
    """Ask Claude to independently rate whether `predicted_angle` looks right
    for `frame_bgr`. Returns (verdict, reasoning); any failure (network,
    rate limit, malformed response, ...) degrades to ("error", <message>) so
    one bad call doesn't take down a whole evaluation run.
    """
    try:
        image_b64 = _encode_jpeg_b64(_resize_for_upload(frame_bgr))
        response = client.messages.create(
            model=_JUDGE_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
                        },
                        {"type": "text", "text": _JUDGE_PROMPT.format(angle=predicted_angle)},
                    ],
                }
            ],
        )
        text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
        return _parse_verdict(text)
    except Exception as exc:
        return "error", f"judge call failed: {exc}"


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description=(
            "Run the pipette-angle detector over a folder of images/videos "
            "and have Claude (vision) independently judge each prediction's "
            "plausibility -- an LLM-as-judge sanity check in the absence of "
            "ground-truth angle labels."
        ),
    )
    parser.add_argument("folder", type=Path, help="folder containing images and/or videos")
    parser.add_argument("-o", "--output", type=Path, default=None, help="CSV output path (default: stdout)")
    parser.add_argument(
        "--use-vision", action="store_true",
        help="enable vision-assisted localization in the detector being evaluated (mirrors the main CLI flag)",
    )
    return parser


def _require_anthropic_client():
    try:
        import anthropic
    except ImportError:
        sys.exit(
            "evaluate.py requires the `anthropic` package, since LLM-as-judge "
            "*is* its purpose (pip install anthropic)."
        )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("evaluate.py requires ANTHROPIC_API_KEY to be set (the judge runs on Claude).")

    return anthropic.Anthropic(api_key=api_key)


def _build_detector_vision_client(use_vision: bool):
    if not use_vision:
        return None
    try:
        return ClaudeVisionLocalizer()
    except Exception as exc:
        print(
            f"warning: --use-vision could not be enabled for the detector ({exc}); "
            "evaluating the classical-only pipeline instead.",
            file=sys.stderr,
        )
        return None


def _evaluate_image(judge_client, detector_vision_client, path: Path, frame_bgr, use_vision: bool):
    result, _ = pipeline.measure_frame(frame_bgr, use_vision=use_vision, vision_client=detector_vision_client)
    return result, frame_bgr


def _evaluate_video(judge_client, detector_vision_client, path: Path, capture, use_vision: bool):
    measurements = list(video.process(capture, use_vision=use_vision, vision_client=detector_vision_client))
    capture.release()

    best = _pick_representative(measurements)
    if best is None:
        return None, None

    frame_idx, result = best
    frame_bgr = _grab_frame(path, frame_idx)
    return result, frame_bgr


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")

    judge_client = _require_anthropic_client()
    detector_vision_client = _build_detector_vision_client(args.use_vision)

    rows: list[list[str]] = []
    for path in _discover_inputs(args.folder):
        kind, payload = _probe(path)
        if kind is None:
            print(f"-- {path.name}: not a readable image or video, skipping", file=sys.stderr)
            continue

        if kind == "image":
            result, frame_bgr = _evaluate_image(judge_client, detector_vision_client, path, payload, args.use_vision)
        else:
            result, frame_bgr = _evaluate_video(judge_client, detector_vision_client, path, payload, args.use_vision)

        if result is None or result.angle is None or frame_bgr is None:
            verdict, reasoning = "n/a", "detector produced no usable angle for this file"
            angle_str = "" if result is None else result.angle_str()
            confidence_str = "0.000" if result is None else f"{result.confidence:.3f}"
        else:
            angle_str = result.angle_str()
            confidence_str = f"{result.confidence:.3f}"
            verdict, reasoning = judge_angle(judge_client, frame_bgr, result.angle)

        print(f"-- {path.name}: predicted={angle_str or 'n/a'} confidence={confidence_str} judge={verdict}", file=sys.stderr)
        rows.append([path.name, angle_str, confidence_str, verdict, reasoning])

    out_stream = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.writer(out_stream)
        writer.writerow(["filename", "predicted_angle", "confidence", "llm_verdict", "llm_reasoning"])
        writer.writerows(rows)
    finally:
        if args.output:
            out_stream.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
