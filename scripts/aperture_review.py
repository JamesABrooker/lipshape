"""Review video: zoomed mouth, live aperture trace and the original audio, side by side.

    python scripts/aperture_review.py clip.mp4 clip.npz -o review.mp4 [--audio clip.wav]

Needs ffmpeg. Useful for checking by ear that aperture closes on /m/, /b/ and /p/.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lipshape import LandmarkSequence, align, compute_measures
from lipshape.indices import LIPS_INNER, LIPS_OUTER
from lipshape.video import read_video

SIDE = 240


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("video")
    p.add_argument("landmarks")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--audio", help="audio file (default: the video's own sound)")
    args = p.parse_args()

    seq = LandmarkSequence.load(args.landmarks)
    m = compute_measures(align(seq))
    t, aperture = m.timestamps_ms / 1000, m["aperture"]
    zoom = SIDE / 1.3 / np.nanmedian(np.ptp(seq.points[seq.valid][:, list(LIPS_OUTER), 0], axis=1))

    fig, ax = plt.subplots(figsize=(6, 3), dpi=80)
    ax.plot(t, aperture)
    ax.axhline(0.02, c="0.7", ls="--", lw=0.8)
    ax.set(xlabel="s", ylabel="aperture (IOD)", title="lip aperture; dashed = 0.02")
    fig.tight_layout()
    fig.canvas.draw()
    plot = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
    box, (x0, x1) = ax.get_window_extent(), ax.get_xlim()
    height, width = plot.shape[:2]

    with tempfile.TemporaryDirectory() as tmp:
        silent = str(Path(tmp) / "silent.mp4")
        with read_video(args.video) as reader:
            writer = cv2.VideoWriter(
                silent, cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, (SIDE + width, height)
            )
            for i, (rgb, _) in enumerate(reader):
                if i >= len(seq):
                    break
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if seq.valid[i]:
                    pts = seq.points[i, :, :2]
                    cx, cy = pts[list(LIPS_OUTER)].mean(0)
                    shift = np.array([SIDE / 2 - zoom * cx, SIDE / 2 - zoom * cy])
                    mat = np.float32([[zoom, 0, shift[0]], [0, zoom, shift[1]]])
                    img = cv2.warpAffine(img, mat, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
                    for idx, c in ((LIPS_OUTER, (0, 200, 255)), (LIPS_INNER, (255, 200, 0))):
                        loop = np.round(pts[list(idx)] * zoom + shift).astype(np.int32)
                        cv2.polylines(img, [loop], True, c, 1, cv2.LINE_AA)
                else:
                    img = cv2.resize(img, (SIDE, SIDE))
                cv2.putText(img, f"{t[i]:.2f}s  ap {aperture[i]:.3f}", (4, SIDE - 8), 0, 0.45,
                            (0, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
                frame = np.zeros((height, SIDE + width, 3), np.uint8)
                frame[:SIDE, :SIDE] = img
                frame[:, SIDE:] = plot
                x = SIDE + int(box.x0 + (t[i] - x0) / (x1 - x0) * box.width)
                cv2.line(frame, (x, int(height - box.y1)), (x, int(height - box.y0)), (0, 0, 255))
                writer.write(frame)
            writer.release()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", args.audio or args.video,
             "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", args.out],
            check=True,
        )  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
