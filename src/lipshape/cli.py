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


def _read_clips(path: str) -> tuple[dict[str, list], list[str] | None]:
    """Clips per speaker from a CSV, and the training speakers if it has a ``split`` column."""
    import csv

    from lipshape.extract import extract
    from lipshape.types import LandmarkSequence

    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} lists no clips")
    if "speaker" not in rows[0] or not {"landmarks", "video"} & set(rows[0]):
        raise ValueError(f"{path} needs a 'speaker' column and a 'landmarks' or 'video' column")
    splits: dict[str, str] = {}
    for n, row in enumerate(rows, start=2):  # check everything before any slow extraction
        speaker = row["speaker"]
        if not speaker or not (row.get("landmarks") or row.get("video")):
            raise ValueError(f"{path} line {n}: speaker or file is empty")
        split = row.get("split") or ""
        if splits.setdefault(speaker, split) != split:
            raise ValueError(f"{path} line {n}: speaker {speaker!r} is in more than one split")
    clips: dict[str, list] = {}
    for row in rows:
        if row.get("landmarks"):
            seq = LandmarkSequence.load(row["landmarks"])
        else:
            seq = extract(row["video"], speaker=row["speaker"])
        clips.setdefault(row["speaker"], []).append(seq)
    if "split" not in rows[0]:
        return clips, None
    train = [s for s, split in splits.items() if split == "train"]
    if not train:
        raise ValueError(f"{path} has a 'split' column, but no speaker is marked 'train'")
    return clips, train


def _cmd_fit(args: argparse.Namespace) -> int:
    import json

    from lipshape.pipeline import Pipeline

    config = json.loads(Path(args.config).read_text()) if args.config else None
    pipe = Pipeline(config)
    clips, train = _read_clips(args.clips)
    path = pipe.fit(clips, train).save(args.output)
    space = pipe.space
    print(
        f"{len(clips)} speakers, {len(space.speakers_)} used for the shape space: "
        f"{space.n_components_} components explain "
        f"{100 * space.explained_variance_ratio_.sum():.1f}% -> {path}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from lipshape.pipeline import Pipeline

    features = Pipeline.load(args.space).run(args.input, args.speaker, model=args.model)
    path = features.save(args.output)
    pct = 100 * features.good.mean() if len(features) else 0.0
    print(f"{args.input}: {len(features)} frames, {pct:.1f}% pass the quality checks -> {path}")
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

    f = sub.add_parser("fit", help="fit speakers and shape space on many clips -> space.npz")
    f.add_argument(
        "clips",
        help="CSV with columns: speaker; landmarks (.npz) or video; optional split "
        "(only speakers marked 'train' shape the PCA)",
    )
    f.add_argument("-o", "--output", required=True, help="output .npz")
    f.add_argument("--config", help="JSON file of settings (default: DEFAULT_CONFIG)")
    f.set_defaults(func=_cmd_fit)

    r = sub.add_parser("run", help="video -> features .npz")
    r.add_argument("input", help="input video, or .npz from `lipshape extract`")
    r.add_argument("--space", required=True, help=".npz from `lipshape fit`")
    r.add_argument("--speaker", help="speaker ID (default: the one stored in a landmarks .npz)")
    r.add_argument("-o", "--output", required=True, help="output .npz")
    r.add_argument("--model", help="path to face_landmarker.task (default: cached download)")
    r.set_defaults(func=_cmd_run)

    d = sub.add_parser("download-model", help="download face_landmarker.task and print its path")
    d.set_defaults(func=_cmd_download_model)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, LookupError, OSError) as e:
        print(f"lipshape: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
