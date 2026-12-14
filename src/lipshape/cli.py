"""Command-line interface: ``lipshape <command> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lipshape import __version__


def _cmd_extract(args: argparse.Namespace) -> int:
    from lipshape.extract import extract

    out = Path(args.output) if args.output else Path(args.input).with_suffix(".npz")
    seq = extract(args.input, model=args.model, speaker=args.speaker)
    path = seq.save(out)
    pct = 100 * seq.n_valid / len(seq) if len(seq) else 0.0
    print(
        f"{args.input}: {len(seq)} frames at {seq.fps:.2f} fps, "
        f"{seq.n_valid} with a face ({pct:.1f}%) -> {path}"
    )
    return 0


def _cmd_overlay(args: argparse.Namespace) -> int:
    from lipshape.overlay import render_overlay
    from lipshape.types import LandmarkSequence

    seq = LandmarkSequence.load(args.landmarks)
    out = render_overlay(
        args.input, seq, args.output, all_points=args.all_points, crop_mouth=args.zoom
    )
    print(f"wrote {out}")
    return 0


def _cmd_download_model(args: argparse.Namespace) -> int:
    from lipshape.model import model_path

    print(model_path())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lipshape", description=__doc__)
    p.add_argument("--version", action="version", version=f"lipshape {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("extract", help="video -> landmarks .npz")
    e.add_argument("input", help="input video")
    e.add_argument("-o", "--output", help="output .npz (default: next to the input)")
    e.add_argument("--speaker", help="speaker ID to store in the file")
    e.add_argument("--model", help="path to face_landmarker.task (default: cached download)")
    e.set_defaults(func=_cmd_extract)

    o = sub.add_parser("overlay", help="draw landmarks on the video, to check tracking")
    o.add_argument("input", help="input video")
    o.add_argument("landmarks", help=".npz from `lipshape extract`")
    o.add_argument("-o", "--output", required=True, help="output .mp4")
    o.add_argument("--all-points", action="store_true", help="also draw all 478 points")
    o.add_argument("--zoom", action="store_true", help="3x zoom on the mouth")
    o.set_defaults(func=_cmd_overlay)

    d = sub.add_parser("download-model", help="download face_landmarker.task and print its path")
    d.set_defaults(func=_cmd_download_model)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
