"""CLI entry point. Reads one image or video file, runs the pipeline, writes CSV."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

from . import pipeline, video


def _load_input(path: Path):
    # Try image first, then video — avoids relying on file extensions.
    img = cv2.imread(str(path))
    if img is not None:
        return "image", img

    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return "video", cap
    cap.release()

    return None, None


def _make_vision_client(use_vision: bool):
    if not use_vision:
        return None

    try:
        from .vision_client import ClaudeVisionLocalizer
    except ImportError as exc:
        print(
            "warning: --use-vision was requested but the `anthropic` package "
            f"is not installed ({exc}); continuing in classical-only mode. "
            "Install it with `pip install anthropic` and set ANTHROPIC_API_KEY "
            "to enable vision-assisted localization.",
            file=sys.stderr,
        )
        return None

    try:
        return ClaudeVisionLocalizer()
    except Exception as exc:  # missing key, bad key, etc.
        print(
            f"warning: --use-vision could not be enabled ({exc}); "
            "continuing in classical-only mode.",
            file=sys.stderr,
        )
        return None


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipette-angle",
        description=(
            "Estimate the angle between a pipette and a tube in a lab "
            "image or video, and report it as CSV (filename, [frame, ] "
            "angle, confidence)."
        ),
    )
    parser.add_argument("input", type=Path, help="path to a single image or video file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="CSV output path (default: write to stdout)",
    )
    parser.add_argument(
        "--use-vision", action="store_true",
        help=(
            "enable Claude-vision-assisted localization alongside the classical "
            "pipeline (requires the `anthropic` package and ANTHROPIC_API_KEY). "
            "Off by default so the tool runs offline with zero external dependencies."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not args.input.exists():
        parser.error(f"input path does not exist: {args.input}")

    kind, payload = _load_input(args.input)
    if kind is None:
        parser.error(f"'{args.input}' could not be read as an image or a video")

    vision_client = _make_vision_client(args.use_vision)

    out_stream = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.writer(out_stream)
        if kind == "image":
            writer.writerow(["filename", "angle", "confidence"])
            result, _ = pipeline.measure_frame(payload, use_vision=args.use_vision, vision_client=vision_client)
            writer.writerow([args.input.name, result.angle_str(), f"{result.confidence:.3f}"])
        else:
            writer.writerow(["filename", "frame", "angle", "confidence"])
            try:
                for frame_idx, result in video.process(payload, use_vision=args.use_vision, vision_client=vision_client):
                    writer.writerow([args.input.name, frame_idx, result.angle_str(), f"{result.confidence:.3f}"])
            finally:
                payload.release()
    finally:
        if args.output:
            out_stream.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
